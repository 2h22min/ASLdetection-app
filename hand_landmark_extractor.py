"""
Hand Landmark Extractor for MediaPipe

This module provides a class to extract and process hand landmark coordinates
from MediaPipe hand detection results.
"""

import cv2
import mediapipe as mp
from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions, HandLandmarkerResult, RunningMode
import numpy as np
from typing import List, Tuple, Optional, Dict, Any
import logging
import warnings
import pandas as pd
from typing import Dict as _DictAlias  # readability alias only

# Tipos auxiliares
HandData = _DictAlias[str, Any]
HandsDataList = List[HandData]
LandmarksArray = np.ndarray  # (21, 3) normalizado ou (21, 2) em pixels

# Conexões padrão entre marcos da mão (compatível com a estrutura do MediaPipe)
HAND_CONNECTIONS: List[Tuple[int, int]] = [
    (0, 1), (1, 2), (2, 3), (3, 4),  # Polegar
    (0, 5), (5, 6), (6, 7), (7, 8),  # Indicador
    (0, 9), (9, 10), (10, 11), (11, 12),  # Médio
    (0, 13), (13, 14), (14, 15), (15, 16),  # Anelar
    (0, 17), (17, 18), (18, 19), (19, 20),  # Mínimo
    (5, 9), (9, 13), (13, 17)  # Palma
]


class HandLandmarkExtractor:
    """
    Extrai e processa coordenadas de marcos (landmarks) de mãos via MediaPipe.

    Este extrator oferece métodos para:
    - Inicializar a detecção de mãos do MediaPipe
    - Processar imagens e extrair landmarks por mão
    - Converter landmarks para formatos normalizados e em pixels
    - Desenhar landmarks e conexões em uma imagem
    """
    
    def __init__(self, 
                 static_image_mode: bool = True,
                 max_num_hands: int = 2,
                 min_detection_confidence: float = 0.5,
                 min_tracking_confidence: float = 0.5,
                 suppress_warnings: bool = True):
        """
        Inicializa o extrator do MediaPipe Hands.

        Args:
            static_image_mode (bool): Se True, trata entradas como imagens
                estáticas. Senão, como livestream.
            max_num_hands (int): Número máximo de mãos para detectar.
            min_detection_confidence (float): Confiança mínima para detecção.
            min_tracking_confidence (float): Confiança mínima para tracking.
            suppress_warnings (bool): Se True, suprime avisos do MediaPipe.
        """
        # Configure logging and warnings if requested
        if suppress_warnings:
            # Suppress MediaPipe warnings
            logging.getLogger('mediapipe').setLevel(logging.ERROR)
            warnings.filterwarnings('ignore', category=UserWarning)
        
        self.process_result: Optional[HandLandmarkerResult] = None # type: ignore
        self.mode_image = static_image_mode
        self.mp_hands_options = HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path='models/hand_landmarker.task'),
            running_mode=RunningMode.IMAGE
                if self.mode_image else RunningMode.LIVE_STREAM,
            num_hands=max_num_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
            result_callback=self.result_callback if not self.mode_image else None
        )
        self.mp_hands = HandLandmarker
        
        # Initialize MediaPipe hands with error handling
        try:
            self.hands = self.mp_hands.create_from_options(self.mp_hands_options)
        except Exception as e:
            print(f"Warning: MediaPipe initialization issue: {e}")
            print("This is usually harmless and hand detection will still work.")
            # Re-initialize with default settings
            self.hands = self.mp_hands.create_from_options(self.mp_hands_options)
        
        # Hand landmark indices for easy reference
        self.landmark_names = [
            'WRIST', 'THUMB_CMC', 'THUMB_MCP', 'THUMB_IP', 'THUMB_TIP',
            'INDEX_FINGER_MCP', 'INDEX_FINGER_PIP', 'INDEX_FINGER_DIP', 'INDEX_FINGER_TIP',
            'MIDDLE_FINGER_MCP', 'MIDDLE_FINGER_PIP', 'MIDDLE_FINGER_DIP', 'MIDDLE_FINGER_TIP',
            'RING_FINGER_MCP', 'RING_FINGER_PIP', 'RING_FINGER_DIP', 'RING_FINGER_TIP',
            'PINKY_MCP', 'PINKY_PIP', 'PINKY_DIP', 'PINKY_TIP'
        ]

    def result_callback(self, result: HandLandmarkerResult, output_image: mp.Image, timestamp_ms: int): # type: ignore
        self.process_result = result

    def process_image_landmarks(self, image: np.ndarray,
            frame_timestamp_ms: int = None,
            JSON_serializable: bool = False) -> List[HandData]:
        """
        Processa uma imagem e retorna APENAS landmarks normalizados por mão detectada.
        Cada dicionário contém: 'handedness', 'landmarks', 'landmarks_normalized'.
        """
        # Validação básica de entrada
        if not isinstance(image, np.ndarray):
            raise TypeError("image deve ser um np.ndarray (BGR)")
        if image.ndim not in (2, 3):
            raise ValueError("image deve ter 2 ou 3 dimensões (HxW ou HxWxC)")
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        # Convert the frame received from OpenCV to a MediaPipe’s Image object.
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_image)
        results = self.process(mp_image, frame_timestamp_ms)

        output: List[Dict[str, Any]] = []
        if results and results.hand_landmarks:
            for idx, hand_landmarks in enumerate(results.hand_landmarks):
                output.append({
                    'handedness': self._get_handedness(results.handedness, idx),
                    'landmarks': self._extract_landmarks(hand_landmarks),
                    'landmarks_normalized': self._extract_landmarks_normalized(hand_landmarks, JSON_serializable)
                })
        return output

    def process_image_landmarks_pixel(self, image: np.ndarray,
            frame_timestamp_ms: int = None,
            JSON_serializable: bool = False) -> List[HandData]:
        """
        Processa uma imagem e retorna APENAS landmarks em pixels por mão detectada.
        Cada dicionário contém: 'handedness', 'landmarks_pixel'.
        """
        # Validação básica de entrada
        if not isinstance(image, np.ndarray):
            raise TypeError("image deve ser um np.ndarray (BGR)")
        if image.ndim not in (2, 3):
            raise ValueError("image deve ter 2 ou 3 dimensões (HxW ou HxWxC)")
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        # Convert the frame received from OpenCV to a MediaPipe’s Image object.
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_image)
        results = self.process(mp_image, frame_timestamp_ms)

        output: List[Dict[str, Any]] = []
        if results and results.hand_landmarks:
            for idx, hand_landmarks in enumerate(results.hand_landmarks):
                output.append({
                    'handedness': self._get_handedness(results.handedness, idx),
                    'landmarks_pixel': self._extract_landmarks_pixel(hand_landmarks, image.shape, JSON_serializable)
                })
        return output

    def process_image_landmarks_bounded(self, image: np.ndarray,
            frame_timestamp_ms: int = None,
            JSON_serializable: bool = False) -> List[HandData]:
        """
        Processa uma imagem e retorna landmarks normalizados geometricamente
        por mão detectada. Cada dicionário contém: 'handedness', 'landmarks_normalized'.

        A diferença com os landmarks normalizados por MediaPipe é que
        em vez de corresponder às coordenadas na imagem, estes correspondem às
        coordenadas no menor quadrado possível que as contém, ignorando posição
        e tamanho das mãos nas imagens. 
        """
        hands_data = self.process_image_landmarks(image, frame_timestamp_ms)
        output: List[Dict[str, Any]] = []
        
        for hand in hands_data:
            landmarks = hand.get('landmarks_normalized', [])
            if not landmarks.any():
                continue

            # landmarks shape: (21, 3)
            xy = landmarks[:, :2]
            z = landmarks[:, 2]

            min_xy = xy.min(axis=0)
            max_xy = xy.max(axis=0)
            center = (min_xy + max_xy) / 2

            side = max(max_xy - min_xy) # longest side of bounding rectangle
            half = side / 2

            # normalize coords and center within square of longest side
            xy_norm = (xy - (center - half)) / side
            z_norm = z / side

            hand['landmarks_normalized'] = np.column_stack([xy_norm, z_norm])
            if JSON_serializable:
                hand['landmarks_normalized'] = hand['landmarks_normalized'
                                                    ].tolist()

            output.append(hand)
        return output

    def process(self, mp_image, frame_timestamp_ms = None):
        # source: https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker/python#run_the_task
        if self.mode_image:     # hand landmarker created with the image mode
            # Perform hand landmarks detection on the provided single image.
            return self.hands.detect(mp_image)
        else:               # hand landmarker created with the live stream mode
            # Send live image data to perform hand landmarks detection.
            # The results are accessible via the `result_callback` provided in
            # the `HandLandmarkerOptions` object.
            self.hands.detect_async(mp_image, frame_timestamp_ms)
            return self.process_result

    def hands_data_to_dataframe(self, hands_data: HandsDataList) -> 'pd.DataFrame':
        """
        Converte uma lista de dicionários de mãos (de process_image) em DataFrame.
        Colunas:
        - 'hand' (Left/Right/Unknown)
        - Uma coluna por eixo de landmark: 'WRIST_x', 'WRIST_y', 'WRIST_z', ...
          usando coordenadas normalizadas em [0,1] (x,y) e z relativo do MediaPipe.
        """

        rows: List[Dict[str, Any]] = []

        for hand_data in hands_data:
            handedness = hand_data.get('handedness', 'Unknown')
            ln = hand_data.get('landmarks_normalized', None)
            landmarks = hand_data.get('landmarks', [])

            flat: Dict[str, Any] = { 'hand': handedness }

            # Prefer normalized ndarray if available; otherwise fall back to dict list
            if isinstance(ln, np.ndarray) and ln.ndim == 2 and ln.shape[0] >= 1 and ln.shape[1] >= 3:
                count = min(len(self.landmark_names), ln.shape[0])
                for idx in range(count):
                    name = self.landmark_names[idx]
                    flat[f'{name}_x'] = float(ln[idx, 0])
                    flat[f'{name}_y'] = float(ln[idx, 1])
                    flat[f'{name}_z'] = float(ln[idx, 2])
            else:
                # Fallback: use per-landmark dicts with names/x/y/z if present
                count = min(len(self.landmark_names), len(landmarks))
                for idx in range(count):
                    name = self.landmark_names[idx]
                    lm = landmarks[idx]
                    flat[f'{name}_x'] = float(lm.get('x', 0.0))
                    flat[f'{name}_y'] = float(lm.get('y', 0.0))
                    flat[f'{name}_z'] = float(lm.get('z', 0.0))

            rows.append(flat)

        return pd.DataFrame(rows)

    def process_image_to_dataframe(self, image: np.ndarray) -> 'pd.DataFrame':
        """
        Processa uma imagem e retorna um DataFrame com uma linha por mão detectada.
        """
        hands = self.process_image_landmarks(image)
        return self.hands_data_to_dataframe(hands)

    def _extract_landmarks(self, hand_landmarks) -> List[Dict[str, float]]:
        """
        Extrai coordenadas de landmarks em formato normalizado.

        Args:
            hand_landmarks: Objeto de landmarks do MediaPipe.

        Returns:
            Lista de dicts com 'name', 'x', 'y', 'z', 'visibility'.
        """
        landmarks = []
        for idx, landmark in enumerate(hand_landmarks):
            landmark_data = {
                'name': self.landmark_names[idx],
                'x': landmark.x,
                'y': landmark.y,
                'z': landmark.z,
                'visibility': getattr(landmark, 'visibility', 1.0)
            }
            landmarks.append(landmark_data)
        return landmarks
    
    def _extract_landmarks_normalized(self, hand_landmarks,
            JSON_serializable: bool = False) -> LandmarksArray | list:
        """
        Extrai landmarks como coordenadas normalizadas (faixa 0-1).

        Args:
            hand_landmarks: Objeto de landmarks do MediaPipe.

        Returns:
            np.ndarray de shape (21, 3) com coordenadas normalizadas.
        """
        landmarks = []
        for landmark in hand_landmarks:
            landmarks.append([landmark.x, landmark.y, landmark.z])
        return landmarks if JSON_serializable else np.array(landmarks)
    
    def _extract_landmarks_pixel(self, hand_landmarks,
            image_shape: Tuple[int, int, int],
            JSON_serializable: bool = False) -> LandmarksArray | list:
        """
        Extrai landmarks em coordenadas de pixels.

        Args:
            hand_landmarks: Objeto de landmarks do MediaPipe.
            image_shape: Shape da imagem (altura, largura, canais).

        Returns:
            np.ndarray de shape (21, 2) com coordenadas em pixels.
        """
        height, width = image_shape[:2]
        landmarks = []
        for landmark in hand_landmarks:
            x = int(landmark.x * width)
            y = int(landmark.y * height)
            landmarks.append([x, y])
        return landmarks if JSON_serializable else np.array(landmarks)
    
    def _get_handedness(self, multi_handedness, hand_idx: int) -> str:
        """
        Obtém a lateralidade (Left/Right) de uma mão detectada.

        Args:
            multi_handedness: Resultado de handedness do MediaPipe.
            hand_idx: Índice da mão.

        Returns:
            'Left', 'Right' ou 'Unknown'.
        """
        if multi_handedness and hand_idx < len(multi_handedness):
            return multi_handedness[hand_idx][0].display_name
        return 'Unknown'
    

    
    def draw_landmarks(self, image: np.ndarray, 
                      landmarks_data: List[HandData]) -> np.ndarray:
        """
        Desenha landmarks em uma imagem usando OpenCV.

        Args:
            image: Imagem de entrada (BGR).
            landmarks_data: Lista de dicionários de mãos.

        Returns:
            Imagem com landmarks e conexões desenhadas.
        """
        output_image = image.copy()
        height, width = image.shape[:2]
        
        for hand_data in landmarks_data:
            landmarks = hand_data['landmarks']
            
            # Draw landmarks as circles
            for landmark in landmarks:
                x = int(landmark['x'] * width)
                y = int(landmark['y'] * height)
                cv2.circle(output_image, (x, y), 3, (0, 255, 0), -1)
            
            # Desenha conexões entre landmarks
            for start_idx, end_idx in HAND_CONNECTIONS:
                if start_idx < len(landmarks) and end_idx < len(landmarks):
                    start_x = int(landmarks[start_idx]['x'] * width)
                    start_y = int(landmarks[start_idx]['y'] * height)
                    end_x = int(landmarks[end_idx]['x'] * width)
                    end_y = int(landmarks[end_idx]['y'] * height)
                    cv2.line(output_image, (start_x, start_y), (end_x, end_y), (255, 0, 0), 2)
        
        return output_image
    
    def close(self) -> None:
        """Libera explicitamente os recursos do MediaPipe Hands."""
        if hasattr(self, 'hands') and self.hands is not None:
            try:
                self.hands.close()
            except Exception:
                # Evita exceções em finalização
                pass

    def __del__(self):
        """Finalizador: delega para close() para liberar recursos."""
        try:
            self.close()
        except Exception:
            pass
