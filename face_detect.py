import cv2
import os

# مسیر تصویر ورودی (اسم فایل رو تغییر بده به تصویر خودت)
img_path = "images/sample.jpeg"

# بارگذاری مدل تشخیص چهره (Haar Cascade)
detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# خواندن تصویر
image = cv2.imread(img_path)
if image is None:
    raise FileNotFoundError(f"Image not found: {img_path}")

# تبدیل به خاکستری
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# تشخیص چهره‌ها
faces = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
print(f"🔎 Found {len(faces)} face(s)")

# کشیدن باکس سبز دور چهره‌ها
for (x, y, w, h) in faces:
    cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 2)

# نمایش تصویر در پنجره
cv2.imshow("Result", image)
cv2.waitKey(0)
cv2.destroyAllWindows()

# ذخیره نتیجه در پوشه outputs
os.makedirs("outputs", exist_ok=True)
out_path = "outputs/result.jpg"
cv2.imwrite(out_path, image)
print("💾 Saved to:", out_path)
