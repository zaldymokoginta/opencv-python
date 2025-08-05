import cv2
import mediapipe as mp
import os

# --- Image Loading ---
# This list will hold the images you want to display.
# Ensure these images are in the same directory as your script.
image_files = ['image1.png', 'image2.png', 'image3.png', 'image4.png', 'image5.png']
overlay_images = [cv2.imread(f) for f in image_files if os.path.exists(f)]

# Check if images were loaded correctly
if len(overlay_images) != 5:
    print("Error: Could not load all 5 images.")
    print("Please make sure 'image1.png' through 'image5.png' are in the script's directory.")
    exit()

# Function to overlay an image (as a solid rectangle)
def place_image_solid(background, overlay, x, y, size):
    # Resize the overlay image to the desired size
    overlay = cv2.resize(overlay, (size, size))
    
    # Get the height and width of the images
    h, w, _ = overlay.shape
    bg_h, bg_w, _ = background.shape

    # Define the region of interest (ROI) on the background
    # Make sure the ROI is within the background boundaries
    y_start = max(y, 0)
    y_end = min(y + h, bg_h)
    x_start = max(x, 0)
    x_end = min(x + w, bg_w)

    # Check if the ROI is valid
    if y_end > y_start and x_end > x_start:
        # Simply place the resized overlay onto the background
        background[y_start:y_end, x_start:x_end] = overlay[0:(y_end-y_start), 0:(x_end-x_start)]
    
    return background

# --- Hand Tracking Setup ---
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.5)
mp_draw = mp.solutions.drawing_utils
cap = cv2.VideoCapture(0)
tip_ids = [4, 8, 12, 16, 20]

while True:
    success, img = cap.read()
    if not success:
        break

    img = cv2.flip(img, 1)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            # --- THIS LINE IS NOW ACTIVE ---
            # It will draw the skeleton and connection points on your hand
            mp_draw.draw_landmarks(img, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            
            landmarks = hand_landmarks.landmark
            fingers = []

            # Thumb
            if landmarks[tip_ids[0]].x < landmarks[tip_ids[0] - 1].x:
                fingers.append(1)
            else:
                fingers.append(0)

            # Four Fingers
            for id in range(1, 5):
                if landmarks[tip_ids[id]].y < landmarks[tip_ids[id] - 2].y:
                    fingers.append(1)
                else:
                    fingers.append(0)
            
            total_fingers = fingers.count(1)

            # --- Display Image based on Gesture ---
            if total_fingers > 0 and total_fingers <= 5:
                # Get position for the image (above the wrist)
                wrist_landmark = landmarks[0]
                h, w, c = img.shape
                center_x = int(wrist_landmark.x * w)
                
                image_size = 150 # The size of the image overlay
                pos_x = center_x - (image_size // 2)
                pos_y = int(landmarks[9].y * h) - image_size - 50 # Position above knuckles

                # Select the image based on finger count
                image_to_display = overlay_images[total_fingers - 1]
                
                # Overlay the selected image using the new solid function
                img = place_image_solid(img, image_to_display, pos_x, pos_y, image_size)

    cv2.imshow("Gesture Image Display", img)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()