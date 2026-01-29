# main.py
import cv2
from ultralytics import YOLO
from PIL import Image


def detect_and_draw(model, image_path, text_prompts, output_path, conf_threshold=0.1):
    # 画像読み込み
    original_image = cv2.imread(image_path)
    if original_image is None:
        raise FileNotFoundError(f"Image not found: {image_path}")

    # 検出対象の設定
    model.set_classes(text_prompts)

    # ウォームアップ（初回は呼び出しオーバーヘッドがかかるため）
    _ = model.predict(
        source=original_image, conf=conf_threshold, save=False, verbose=False
    )

    # ゼロショット推論としきい値フィルタリング
    results = model.predict(
        source=original_image, conf=conf_threshold, save=False, verbose=True
    )

    # 画像の保存
    annotated_frame = results[0].plot()
    cv2.imwrite(output_path, annotated_frame)
    print(f"Result saved to: {output_path}")

    # 画像の表示
    rgb_image = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb_image)
    pil_img.show()


if __name__ == "__main__":
    # モデルのロード (初回実行時にダウンロードされる)
    yolo_model = YOLO("yolov8s-world.pt")

    # 推論と描画
    detect_and_draw(yolo_model, "vegetables.jpg", ["carrot"], "result.jpg", 0.3)
