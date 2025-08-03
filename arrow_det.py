import cv2
import numpy as np

def detect_direction(frame, templates, template_names):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5,5), 0)
    edged = cv2.Canny(blurred, 50, 150)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5,5))
    closed = cv2.morphologyEx(edged, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
   
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area > 3000:    # Tune for your setup
            x,y,w,h = cv2.boundingRect(cnt)
            roi = gray[y:y+h, x:x+w]
            best_score = -1
            best_direction = None
            for idx, template in enumerate(templates):
                try:
                    roi_resized = cv2.resize(roi, template.shape[::-1])
                except:
                    continue
                res = cv2.matchTemplate(roi_resized, template, cv2.TM_CCOEFF_NORMED)
                score = np.max(res)
                if score > best_score:
                    best_score = score
                    best_direction = template_names[idx]
            if best_score > 0.5:  # Threshold—adjust as needed
                cv2.putText(frame, f'Arrow: {best_direction}', (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
                cv2.rectangle(frame, (x,y), (x+w, y+h), (0,255,0), 2)
                print(f"Detected arrow direction: {best_direction} (score: {best_score:.3f})")
    return frame

# Load all templates
template_fnames = ['arrow_left.jpg', 'arrow_right.jpg', 'arrow_up.jpg', 'arrow_down.jpg']
template_names = ['LEFT', 'RIGHT', 'UP', 'DOWN']
templates = []
for fname in template_fnames:
    t = cv2.imread(fname, 0)
    if t is None:
        print(f"Template {fname} not found! Add it to the folder.")
        exit()
    templates.append(t)

cap = cv2.VideoCapture(0)
while True:
    ret, frame = cap.read()
    if not ret:
        break
    processed = detect_direction(frame, templates, template_names)
    cv2.imshow("Arrow Detection", processed)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
cap.release()
cv2.destroyAllWindows()
