"""Fase 4: Aplicação Cliente
Esta aplicação permite interagir com o sistema de classificação de língua
gestual através da câmara do computador.
Teclas:
- 'q': sair
"""
import asyncio
import aiohttp
import cv2
import logging
import time
from hand_landmark_extractor import HandLandmarkExtractor
from pprint import pprint

# Constantes de janela e gravação
WINDOW_NAME = "ASL Detector"
CAM_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(message)s",
    level=logging.INFO)

def draw_subtitle(img, text,
        font=cv2.FONT_HERSHEY_PLAIN,
        bottom_right=(FRAME_WIDTH, FRAME_HEIGHT),
        font_scale=4,
        font_thickness=2,
        text_color=(0, 255, 255),
        text_color_bg=(0, 0, 0)
        ):
    # based on https://stackoverflow.com/a/65146731
    x, y = bottom_right
    text_size, _ = cv2.getTextSize(text, font, font_scale, font_thickness)
    text_w, text_h = text_size
    x, y = x - text_w, y - text_h
    cv2.rectangle(img, (x, y), bottom_right, text_color_bg, -1)
    cv2.putText(img, text, (x, y + text_h + font_scale - 1), font, font_scale, text_color, font_thickness)

    return text_size

async def request_prediction(session, json_data, queue):
    async with session.post('predict', json=json_data) as r:
        logging.info("Server responded")
        if r.ok:
            response_data = await r.json()
            pprint(response_data)
            second_conf = max(p for p in 
                response_data['probs'].values()
                if round(p, 4) != round(response_data['confidence'], 4)
            )
            if response_data['confidence'] - second_conf > 0.05:
                # ignore incertain classifications
                await put_or_replace(queue['prediction'], response_data)

async def cam_detector(queue):
    extractor = HandLandmarkExtractor(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.5,
        suppress_warnings=True
    )
    cap = cv2.VideoCapture(CAM_INDEX)
    if not cap.isOpened():
        print("Error: Could not open camera")
        extractor.close()
        return

    # Define resolução
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    last_pred = {'time': 0}
    try:
        while True:
            curr_time = time.time()

            ok, frame = cap.read()
            if not ok:
                break
            
            frame = cv2.flip(frame, 1)  # Espelhar para experiência mais natural

            # Processar e desenhar landmarks
            hands_data = extractor.process_image_landmarks_bounded(
                frame, int(curr_time*1000), JSON_serializable=True)
            await put_or_replace(queue['landmarks'], hands_data)
            
            try:
                gesture_prediction = queue['prediction'].get_nowait()
                queue['prediction'].task_done()
                last_pred = {
                    'time': curr_time,
                    'gesture': gesture_prediction,
                }
                # cv2.putText(frame, f"Hands: {len(hands_data)}", (10, 30),
                #             cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            except asyncio.QueueEmpty:
                await asyncio.sleep(0)  # let other coroutines run anyway
            finally:
                if last_pred['time'] > curr_time - 4:
                    # last predicted letter as subtitle for up to 4 secs
                    draw_subtitle(frame, '{} {:.2f}%'.format(
                        last_pred['gesture']['class'],
                        last_pred['gesture']['confidence']*100
                    ))
            
            # Overlay de ajuda
            cv2.putText(frame, "q: sair", (10, 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

            cv2.imshow(WINDOW_NAME, frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            # elif key == ord('s') and hands_data:
            #     # Salva CSV (append) e imagem atual
            #     try:
            #         file_exists = os.path.exists(CSV_OUTPUT_PATH)
            #         df.to_csv(CSV_OUTPUT_PATH, mode='a', header=not file_exists, index=False)
            #         cv2.imwrite(IMG_OUTPUT_PATH, frame)
            #         print(f"Saved: {CSV_OUTPUT_PATH}, {IMG_OUTPUT_PATH}")
            #     except Exception as e:
            #         print(f"Error saving to {CSV_OUTPUT_PATH} / {IMG_OUTPUT_PATH}: {e}")
        
    finally:
        cap.release()
        extractor.close()
        cv2.destroyAllWindows()

async def gesture_predictor(queue):
    async with aiohttp.ClientSession('http://localhost:5002/') as session:
        while True:
            hands_data = await queue['landmarks'].get()
            if hands_data:
                logging.info("Landmarks detected")
                pprint(hands_data)
                logging.info("Requesting to server")
                asyncio.create_task(request_prediction(session, hands_data, queue))
            queue['landmarks'].task_done()
    
async def put_or_replace(queue, item):
    if queue.full():
        queue.get_nowait()  # drop oldest
        queue.task_done()
    await queue.put(item)

async def main():
    queue = {
        'landmarks': asyncio.Queue(maxsize=1),
        'prediction': asyncio.Queue(maxsize=1)
    }
    async with asyncio.TaskGroup() as tg:
        tg.create_task(cam_detector(queue))
        tg.create_task(gesture_predictor(queue))

if __name__ == "__main__":
    asyncio.run(main())
