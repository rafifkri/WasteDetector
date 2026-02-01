from ultralytics import YOLO
import cv2
import os
import random

def run_prediction_random():
    # 1. Setup Path & Folder
    # Pastikan path model ini betul mengikut folder 'runs' kau
    model_path = 'result_yolo_train/experiment_1/weights/best.pt' 
    test_dir = 'data/split/test'
    output_dir = 'output/yolo_results'
    os.makedirs(output_dir, exist_ok=True)

    if not os.path.exists(model_path):
        print(f"Error: Model {model_path} tidak dijumpai!")
        return

    # 2. Kumpul semua imej dari folder test secara rekursif
    all_images = []
    for root, dirs, files in os.walk(test_dir):
        for file in files:
            if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                all_images.append(os.path.join(root, file))

    if not all_images:
        print(f"Error: Tiada imej dijumpai dalam {test_dir}")
        return

    # 3. Pilih satu imej secara rawak
    random_image_path = random.choice(all_images)
    print(f"Imej terpilih secara rawak: {random_image_path}")

    # 4. Load Model YOLO
    model = YOLO(model_path)

    # 5. Jalankan Deteksi
    results = model.predict(source=random_image_path, conf=0.5)

    # 6. Simpan hasil
    for r in results:
        im_array = r.plot() # BGR format dari OpenCV
        base_name = os.path.basename(random_image_path)
        save_path = os.path.join(output_dir, f"random_detected_{base_name}")
        
        cv2.imwrite(save_path, im_array)
        print(f"Hasil deteksi rawak disimpan di: {save_path}")

        # Tampilkan secara visual (optional)
        # cv2.imshow('Random Detection Result', im_array)
        # cv2.waitKey(0)
        # cv2.destroyAllWindows()

if __name__ == "__main__":
    run_prediction_random()