import cv2

for i in range(5):
    cap = cv2.VideoCapture(i)
    if cap.isOpened():
        ret, frame = cap.read()
        if ret:
            print(f"Kamera {i}: ÇALIŞIYOR ({frame.shape})")
        else:
            print(f"Kamera {i}: açıldı ama frame yok")
        cap.release()
    else:
        print(f"Kamera {i}: yok")