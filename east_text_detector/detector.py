import cv2
import numpy as np

class EASTDetector:
    """
    EAST (Efficient and Accurate Scene Text) Detector
    Detects text regions in images using a pre-trained EAST model
    """
    
    def __init__(self, model_path, confidence_threshold=0.5, nms_threshold=0.4):
        """
        Initialize EAST detector
        
        Args:
            model_path: Path to frozen EAST model (.pb file)
            confidence_threshold: Minimum confidence for text detection
            nms_threshold: Non-maximum suppression threshold
        """
        self.model_path = model_path
        self.confidence_threshold = confidence_threshold
        self.nms_threshold = nms_threshold
        self.net = cv2.dnn.readNet(model_path)
        
        # EAST model output layer names
        self.layer_names = [
            "feature_fusion/Conv_7/Sigmoid",  # Confidence scores
            "feature_fusion/concat_3"          # Geometry data
        ]
    
    def detect(self, image, input_width=320, input_height=320):
        """
        Detect text regions in an image
        
        Args:
            image: Input image (BGR format)
            input_width: Width to resize image for model input
            input_height: Height to resize image for model input
        
        Returns:
            boxes: Detected bounding boxes
            confidences: Confidence scores for each box
            indices: Indices of boxes after NMS
            width_ratio: Ratio to scale back to original width
            height_ratio: Ratio to scale back to original height
        """
        orig_height, orig_width = image.shape[:2]
        
        # Calculate ratios for scaling back to original size
        width_ratio = orig_width / float(input_width)
        height_ratio = orig_height / float(input_height)
        
        # Prepare image for model input
        blob = cv2.dnn.blobFromImage(
            image, 
            scalefactor=1.0, 
            size=(input_width, input_height),
            mean=(123.68, 116.78, 103.94),
            swapRB=True, 
            crop=False
        )
        
        # Run forward pass
        self.net.setInput(blob)
        scores, geometry = self.net.forward(self.layer_names)
        
        # Decode predictions
        boxes, confidences = self.decode_predictions(scores, geometry)
        
        # Apply non-maximum suppression
        indices = cv2.dnn.NMSBoxesRotated(
            boxes, 
            confidences, 
            self.confidence_threshold, 
            self.nms_threshold
        )
        
        return boxes, confidences, indices, width_ratio, height_ratio
    
    def decode_predictions(self, scores, geometry):
        """
        Decode EAST model predictions
        
        Args:
            scores: Confidence scores from model
            geometry: Geometry data from model
        
        Returns:
            boxes: List of rotated rectangles
            confidences: List of confidence scores
        """
        num_rows, num_cols = scores.shape[2:4]
        boxes = []
        confidences = []
        
        # Loop over rows and columns
        for y in range(num_rows):
            scores_data = scores[0, 0, y]
            x_data0 = geometry[0, 0, y]
            x_data1 = geometry[0, 1, y]
            x_data2 = geometry[0, 2, y]
            x_data3 = geometry[0, 3, y]
            angles_data = geometry[0, 4, y]
            
            for x in range(num_cols):
                score = scores_data[x]
                
                # Filter out low confidence predictions
                if score < self.confidence_threshold:
                    continue
                
                # Calculate offset
                offset_x = x * 4.0
                offset_y = y * 4.0
                
                # Extract rotation angle
                angle = angles_data[x]
                cos = np.cos(angle)
                sin = np.sin(angle)
                
                # Extract box dimensions
                h = x_data0[x] + x_data2[x]
                w = x_data1[x] + x_data3[x]
                
                # Calculate center of box
                center_x = offset_x + (cos * x_data1[x]) + (sin * x_data2[x])
                center_y = offset_y - (sin * x_data1[x]) + (cos * x_data2[x])
                
                # Create rotated rectangle
                boxes.append(((center_x, center_y), (w, h), -angle * 180.0 / np.pi))
                confidences.append(float(score))
        
        return boxes, confidences