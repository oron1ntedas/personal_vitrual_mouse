import cv2
from ultralytics import YOLO
from deepface import DeepFace
import numpy as np
from face_functionality import HandController  # Импорт класса

# Инициализация HandController
hand_controller = HandController()

# Загрузка модели YOLO
model = YOLO("yolov8n_100e.pt")  # Заменить на yolov8n-100e.pt при необходимости

# Загрузка эталонного лица и извлечение эмбеддинга
target_embedding = DeepFace.represent(
    img_path="target_face0.jpg", model_name="Facenet", enforce_detection=False
)[0]["embedding"]

# Порог косинусного сходства: ближе к 1 — больше сходство
similarity_threshold = 0.7

# Видео поток с вебкамеры
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    frame = cv2.flip(frame, 1)
    if not ret:
        break

    results = model(frame)
    target_found = False
    other_found = False

    for result in results:
        for box in result.boxes.xyxy.cpu().numpy():
            x1, y1, x2, y2 = map(int, box)
            face = frame[y1:y2, x1:x2]
            if face.size == 0:
                continue

            try:
                # Получаем эмбеддинг лица
                embedding = DeepFace.represent(
                    img_path=face, model_name='Facenet', enforce_detection=False
                )[0]["embedding"]

                # Косинусное сходство
                similarity = np.dot(target_embedding, embedding) / (
                    np.linalg.norm(target_embedding) * np.linalg.norm(embedding)
                )

                if similarity > similarity_threshold:
                    target_found = True
                    label = f"Target ({similarity:.2f})"
                    color = (0, 255, 0)
                else:
                    other_found = True
                    label = f"Other ({similarity:.2f})"
                    color = (0, 0, 255)

                # Отрисовка
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, label, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            except:
                continue

    # Логика активности нужного лица
    target_face_active = target_found and not other_found

    # Управление HandController
    if target_face_active and not hand_controller.is_functionality_active():
        hand_controller.activate()
    elif not target_face_active and hand_controller.is_functionality_active():
        hand_controller.deactivate()

    # Обработка кадра для управления руками (если активно)
    frame = hand_controller.process_frame(frame)

    # Визуальный статус
    status_text = "ACTIVE" if target_face_active else "INACTIVE"
    status_color = (0, 255, 0) if target_face_active else (0, 0, 255)
    cv2.putText(frame, f"Status: {status_text}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, status_color, 2)

    cv2.imshow("Face Recognition", frame)

    if cv2.waitKey(1) & 0xFF == 27:  # Esc
        break

cap.release()
cv2.destroyAllWindows()