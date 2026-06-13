import cv2
import numpy as np
import pickle

# oad your pre-trained eigenspace, models, and NAMES list
with open('trained_brain.pkl', 'rb') as f:
    brain = pickle.load(f)

W = brain['W']
mean_face = brain['mean_face']
family_models = brain['family_models']
person_names = brain['person_names']

# Define window name as a variable to keep things clean
window_name = 'Robot Eye'

# capture live feed
video_capture = cv2.VideoCapture(0)
cv2.namedWindow(window_name)

print("System Ready!")
print(" -> Press 'SPACEBAR' to freeze the frame and select your custom crop.")
print(" -> Click and drag with your mouse, then press ENTER/SPACEBAR to confirm the crop.")
print(" -> Press 'q' or click the 'X' button to exit.")

try:
    while True:
        ret, frame = video_capture.read()
        if not ret: 
            print("Failed to grab frame from camera.")
            break

        # Show the live video feed
        cv2.imshow(window_name, frame)
        
        # Check if the user clicked the window's close/cross button
        if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
            print("\nWindow closed via cross button. Exiting...")
            break
            
        key = cv2.waitKey(1) & 0xFF
        
        # If user presses Spacebar, instantly process the face
        if key == ord(' '):
            print("Processing face...")
            
            # Freeze the frame and allow custom mouse cropping
            # Drag a box around your face, then press ENTER or SPACE
            roi = cv2.selectROI(window_name, frame, fromCenter=False, showCrosshair=True)
            x, y, w_box, h_box = roi
            
            # Forcefully close the temporary ROI selector window to unfreeze Linux UI
            
            
            # Ensure the user actually drew a valid bounding box
            if w_box > 0 and h_box > 0:
                # Crop to your custom selection
                img_cropped = frame[y:y+h_box, x:x+w_box]
                
                img_gray = cv2.cvtColor(img_cropped, cv2.COLOR_BGR2GRAY)
                img_resized = cv2.resize(img_gray, (100, 100))
                
                # --- DEBUGGING WINDOW ---
                # This opens a small window showing the exact $100\times100$ matrix the math receives
                cv2.imshow('What the Robot Sees', img_resized)
                cv2.waitKey(1)  # Refresh GUI to draw the new window instantly
                
                img_flat = img_resized.flatten().reshape(-1, 1)
                
                # Eigenfaces Recognition Pipeline
                live_centered = img_flat - mean_face
                live_coordinates = np.dot(W.T, live_centered).flatten()
                
                # Find closest family profile
                best_match_label = None
                min_distance = float('inf')
                for label, model_profile in family_models.items():
                    distance = np.linalg.norm(live_coordinates - model_profile)
                    if distance < min_distance:
                        min_distance = distance
                        best_match_label = label
                        
                # Output results using the actual folder names!
                if min_distance > 7000.0:
                    print(f"Result: Unknown Stranger (Distance: {min_distance:.2f})")
                else:
                    actual_name = person_names[best_match_label]
                    print(f"Result: Match Found! Name: {actual_name} (Distance: {min_distance:.2f})")
            else:
                print("Custom cropping cancelled or invalid box selection.")
                
        # If user presses 'q', exit
        elif key == ord('q'):
            print("\n'q' pressed. Exiting...")
            break

finally:
    video_capture.release()
    cv2.destroyAllWindows()
    # Forcefully pump the event queue to clear the hung window frame on Linux
    for i in range(5):
        cv2.waitKey(1)
    print("Camera and windows closed successfully.")