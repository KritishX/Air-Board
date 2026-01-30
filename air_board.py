import cv2
import numpy as np
import mediapipe as mp

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

class AirBoard:
    def __init__(self):
        self.cap = cv2.VideoCapture(0)
        self.cap.set(3, 1280)
        self.cap.set(4, 720)
        
        self.canvas = None
        self.xp, self.yp = 0, 0
        
        # Smoothness settings
        self.sm_factor = 5
        self.prev_x, self.prev_y = 0, 0
        
        # Color Palette (Modern Minimalist)
        self.colors = [
            (255, 255, 255), # White
            (255, 59, 48),   # Red
            (255, 149, 0),   # Orange
            (255, 204, 0),   # Yellow
            (52, 199, 89),   # Green
            (0, 122, 255),   # Blue
            (88, 86, 214),   # Indigo
            (175, 82, 222),  # Purple
        ]
        self.color_index = 0
        self.brush_thickness = 8
        self.eraser_thickness = 80
        
        # UI Settings
        self.header_height = 100
        self.palette_start_x = 300
        self.palette_spacing = 80
        self.circle_radius = 25

    def get_fingers_up(self, lm_list):
        fingers = []
        # Thumb (check if tip is to the left/right of joint based on hand orientation)
        # Using a simple Y-coord check for most fingers
        if lm_list[4][1] < lm_list[3][1]: # Simplified for right hand
            fingers.append(1)
        else:
            fingers.append(0)
            
        # 4 Fingers
        for id in range(1, 5):
            if lm_list[mp_hands.HandLandmark(id * 4 + 4)][2] < lm_list[mp_hands.HandLandmark(id * 4 + 2)][2]:
                fingers.append(1)
            else:
                fingers.append(0)
        return fingers

    def draw_ui(self, img):
        # Semi-transparent header
        overlay = img.copy()
        cv2.rectangle(overlay, (0, 0), (1280, self.header_height), (40, 40, 40), cv2.FILLED)
        cv2.addWeighted(overlay, 0.7, img, 0.3, 0, img)

        # Draw color circles
        for i, color in enumerate(self.colors):
            center = (self.palette_start_x + i * self.palette_spacing, 50)
            # Selection ring
            if i == self.color_index:
                cv2.circle(img, center, self.circle_radius + 5, (255, 255, 255), 2)
            cv2.circle(img, center, self.circle_radius, color, cv2.FILLED)

        # Instructions (Minimal)
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(img, "POINT: Draw", (20, 40), font, 0.6, (200, 200, 200), 1)
        cv2.putText(img, "PEACE: Select", (20, 65), font, 0.6, (200, 200, 200), 1)
        cv2.putText(img, "PALM: Erase", (20, 90), font, 0.6, (200, 200, 200), 1)
        cv2.putText(img, "Press 'Q' to quit", (1100, 950 if img.shape[0] > 900 else 700), font, 0.5, (100, 100, 100), 1)

    def run(self):
        print("Air Board v2.0 Started.")
        while self.cap.isOpened():
            success, img = self.cap.read()
            if not success: break
            
            img = cv2.flip(img, 1)
            if self.canvas is None:
                self.canvas = np.zeros_like(img)

            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            results = hands.process(img_rgb)

            if results.multi_hand_landmarks:
                for hand_lms in results.multi_hand_landmarks:
                    lm_list = []
                    for id, lm in enumerate(hand_lms.landmark):
                        h, w, c = img.shape
                        lm_list.append([id, int(lm.x * w), int(lm.y * h)])

                    if lm_list:
                        fingers = self.get_fingers_up(lm_list)
                        x1, y1 = lm_list[8][1:] # Index tip
                        
                        # Smooth coordinates
                        curr_x = self.prev_x + (x1 - self.prev_x) / self.sm_factor
                        curr_y = self.prev_y + (y1 - self.prev_y) / self.sm_factor
                        cx, cy = int(curr_x), int(curr_y)

                        # Mode Detection
                        # 1. Palm (All fingers up) -> Eraser
                        if sum(fingers) >= 4:
                            cv2.circle(img, (cx, cy), self.eraser_thickness//2, (200, 200, 200), 2)
                            if self.xp != 0:
                                cv2.line(self.canvas, (self.xp, self.yp), (cx, cy), (0, 0, 0), self.eraser_thickness)
                            self.xp, self.yp = cx, cy

                        # 2. Selection Mode (Index + Middle)
                        elif fingers[1] and fingers[2]:
                            self.xp, self.yp = 0, 0
                            cv2.circle(img, (cx, cy), 15, self.colors[self.color_index], 2)
                            
                            # Select color from UI
                            if cy < self.header_height:
                                for i in range(len(self.colors)):
                                    center_x = self.palette_start_x + i * self.palette_spacing
                                    if center_x - 30 < cx < center_x + 30:
                                        self.color_index = i

                        # 3. Drawing Mode (Only Index up)
                        elif fingers[1] and not fingers[2]:
                            cv2.circle(img, (cx, cy), self.brush_thickness, self.colors[self.color_index], cv2.FILLED)
                            if self.xp == 0:
                                self.xp, self.yp = cx, cy
                            
                            cv2.line(self.canvas, (self.xp, self.yp), (cx, cy), self.colors[self.color_index], self.brush_thickness)
                            self.xp, self.yp = cx, cy
                        
                        else:
                            self.xp, self.yp = 0, 0
                            
                        self.prev_x, self.prev_y = curr_x, curr_y

            # UI and Blending
            self.draw_ui(img)
            
            img_gray = cv2.cvtColor(self.canvas, cv2.COLOR_BGR2GRAY)
            _, img_inv = cv2.threshold(img_gray, 20, 255, cv2.THRESH_BINARY_INV)
            img_inv = cv2.cvtColor(img_inv, cv2.COLOR_GRAY2BGR)
            img = cv2.bitwise_and(img, img_inv)
            img = cv2.bitwise_or(img, self.canvas)

            cv2.imshow("Air Board Pro", img)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        self.cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    AirBoard().run()