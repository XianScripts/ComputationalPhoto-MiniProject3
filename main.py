import cv2
# Open the camera
cap = cv2.VideoCapture(2)
# Initialize the background subtractor
bg_subtractor = cv2.createBackgroundSubtractorMOG2()
while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    # Apply the background subtraction
    fg_mask = bg_subtractor.apply(frame)
    
    # Apply thresholding to create a binary mask
    _, thresholded = cv2.threshold(fg_mask, 100, 255, cv2.THRESH_BINARY)
    
    # Find contours in the binary mask
    contours, _ = cv2.findContours(thresholded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Loop through the detected contours
    for contour in contours:
        # Filter out small contours
        if cv2.contourArea(contour) > 1000:
            x, y, w, h = cv2.boundingRect(contour)
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            # Trigger an alarm, send notifications, or perform an action here
    
    # Display the result
    cv2.imshow("Motion Detection", frame)
    
    # Exit the loop if 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
# Release the camera and close the window
cap.release()
cv2.destroyAllWindows()