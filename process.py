import time
import cv2
import numpy as np
import os


class ImageProcessor:
    """
    Class for processing images from camera feed
    Implements computer vision techniques from ProjectProgress.txt
    """
    
    def __init__(self):
        """Initialize image processor with calibration parameters"""
        self.camera_matrix = None  # Camera calibration matrix
        self.dist_coeffs = None    # Distortion coefficients
        self.homography_matrix = None  # Homography transformation matrix
        self.previous_frame = None  # For motion detection
        self.tracked_objects = []   # For object tracking
    
    # =============================================================================
    # STEP 1: BASIC IMAGE CAPTURE (Weeks 1-2)
    # Topic: Introduction to Computer Vision, Images as Functions & Filtering
    # =============================================================================
    
    def capture_and_save_image(self, bgr_img, filename):
        """
        Capture and save static image from camera
        
        Args:
            bgr_img: Input image in BGR format (numpy array)
            filename: Path to save the image
            
        Returns:
            bool: True if successful, False otherwise
        """
        try:
            # 1. Check if input image is valid
            if bgr_img is None or not isinstance(bgr_img, np.ndarray):
                return False

            # 2. Create CapturedImage directory if it does not exist
            save_dir = "CapturedImage"
            if not os.path.exists(save_dir):
                os.makedirs(save_dir)

            # Combine path
            save_path = os.path.join(save_dir, filename)

            # 3. Save image
            success = cv2.imwrite(save_path, bgr_img)

            return success

        except Exception as e:
            print("Error saving image:", e)
            return False
    
    def convert_to_grayscale(self, bgr_img):
        """
        Convert BGR image to grayscale
        
        Args:
            bgr_img: Input image in BGR format
            
        Returns:
            Grayscale image
        """
        if bgr_img is None:
            return None

        # Convert image from BGR to Grayscale
        gray_img = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
        return gray_img
    
    def apply_gaussian_filter(self, img, kernel_size=(5, 5), sigma=1.0):
        """
        Apply Gaussian filtering to reduce noise
        
        Args:
            img: Input image
            kernel_size: Size of Gaussian kernel (must be odd)
            sigma: Standard deviation
            
        Returns:
            Filtered image
        """
        if img is None:
            return None

        # Apply Gaussian Blur
        filtered_img = cv2.GaussianBlur(img, kernel_size, sigma)
        return filtered_img
    
    # =============================================================================
    # STEP 2: IMAGE PREPROCESSING (Week 3)
    # Topic: Image Operations (Edge Detection, Convolution)
    # =============================================================================

    def detect_edges_canny(self, img, threshold1=50, threshold2=150):
        """
        Detect edges using Canny edge detector
        
        Args:
            img: Input grayscale image
            threshold1: Lower threshold for hysteresis
            threshold2: Upper threshold for hysteresis
            
        Returns:
            Edge map (binary image)
        """
        if img is None:
            return None
        
        # Use Canny edge detection
        edges = cv2.Canny(img, threshold1, threshold2)
        return edges
    
    def preprocess_image(self, bgr_img):
        """
        Complete preprocessing pipeline: grayscale + Gaussian + edge detection
        
        Args:
            bgr_img: Input image in BGR format
            
        Returns:
            dict: Dictionary containing intermediate results
                  {'grayscale': ..., 'filtered': ..., 'edges': ...}
        """
        if bgr_img is None:
            return None
        
        # 1. Convert to grayscale
        grayscale = self.convert_to_grayscale(bgr_img)
        
        # 2. Apply Gaussian filter
        filtered = self.apply_gaussian_filter(grayscale, kernel_size=(5, 5), sigma=1.0)
        
        # 3. Detect edges with Canny
        edges = self.detect_edges_canny(filtered, threshold1=50, threshold2=150)
        
        # 4. Return dictionary containing all results
        results = {
            'grayscale': grayscale,
            'filtered': filtered,
            'edges': edges
        }
        
        return results
    
    # =============================================================================
    # STEP 3: COLOR SPACE CONVERSION & SEGMENTATION (Week 4)
    # Topic: Color Spaces, Segmentation, Morphology
    # =============================================================================
    
    def convert_to_hsv(self, bgr_img):
        """
        Convert BGR image to HSV color space
        
        Args:
            bgr_img: Input image in BGR format
            
        Returns:
            Image in HSV color space
        """
        if bgr_img is None:
            return None
        
        # Convert from BGR to HSV
        hsv_img = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2HSV)
        return hsv_img
    
    def segment_by_color(self, bgr_img, lower_bound, upper_bound):
        """
        Segment image by color thresholding in HSV space
        
        Args:
            bgr_img: Input image in BGR format
            lower_bound: Lower HSV bound (e.g., np.array([0, 100, 100]))
            upper_bound: Upper HSV bound (e.g., np.array([10, 255, 255]))
            
        Returns:
            Binary mask of segmented regions
        """
        if bgr_img is None:
            return None
        
        # 1. Convert to HSV
        hsv_img = self.convert_to_hsv(bgr_img)
        
        # 2. Create mask based on color range
        mask = cv2.inRange(hsv_img, lower_bound, upper_bound)
        
        return mask
    
    def apply_morphology(self, binary_img, operation='close', kernel_size=(5, 5)):
        """
        Apply morphological operations (erosion/dilation)
        
        Args:
            binary_img: Input binary image
            operation: 'erode', 'dilate', 'open', or 'close'
            kernel_size: Size of structuring element
            
        Returns:
            Image after morphological operation
        """
        if binary_img is None:
            return None
        
        # Create kernel
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, kernel_size)
        
        # Apply corresponding operation
        if operation == 'erode':
            result = cv2.erode(binary_img, kernel, iterations=1)
        elif operation == 'dilate':
            result = cv2.dilate(binary_img, kernel, iterations=1)
        elif operation == 'open':
            result = cv2.morphologyEx(binary_img, cv2.MORPH_OPEN, kernel)
        elif operation == 'close':
            result = cv2.morphologyEx(binary_img, cv2.MORPH_CLOSE, kernel)
        else:
            result = binary_img
        
        return result
    
    def segment_and_morphology(self, bgr_img, lower_bound, upper_bound):
        """
        Complete segmentation pipeline: HSV -> inRange -> morphology
        
        Args:
            bgr_img: Input image in BGR format
            lower_bound: Lower HSV bound
            upper_bound: Upper HSV bound
            
        Returns:
            dict: Contains mask, opened, closed results
        """
        if bgr_img is None:
            return None
        
        # 1. Color segmentation
        mask = self.segment_by_color(bgr_img, lower_bound, upper_bound)
        
        # 2. Apply opening (remove small noise)
        opened = self.apply_morphology(mask, operation='open', kernel_size=(5, 5))
        
        # 3. Apply closing (fill holes)
        closed = self.apply_morphology(opened, operation='close', kernel_size=(7, 7))
        
        return {
            'mask': mask,
            'opened': opened,
            'closed': closed
        }
    
    # =============================================================================
    # STEP 4: HOMOGRAPHY AND CALIBRATION (Week 5)
    # Topic: Camera & Calibration
    # =============================================================================
    
    def calibrate_camera(self, calibration_images, pattern_size=(9, 6)):
        """
        Calibrate camera using checkerboard pattern
        
        Args:
            calibration_images: List of calibration images (file paths or numpy arrays)
            pattern_size: Checkerboard pattern size (columns, rows)
            
        Returns:
            tuple: (camera_matrix, dist_coeffs, success)
        """
        try:
            # Prepare object points (0,0,0), (1,0,0), (2,0,0) ....,(8,5,0)
            objp = np.zeros((pattern_size[0] * pattern_size[1], 3), np.float32)
            objp[:, :2] = np.mgrid[0:pattern_size[0], 0:pattern_size[1]].T.reshape(-1, 2)
            
            objpoints = []  # 3d points in real world space
            imgpoints = []  # 2d points in image plane
            
            for img_path in calibration_images:
                # Read image
                if isinstance(img_path, str):
                    img = cv2.imread(img_path)
                else:
                    img = img_path
                
                if img is None:
                    continue
                
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                
                # Find checkerboard corners
                ret, corners = cv2.findChessboardCorners(gray, pattern_size, None)
                
                if ret:
                    objpoints.append(objp)
                    
                    # Refine corners
                    corners2 = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1),
                                               (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001))
                    imgpoints.append(corners2)
            
            if len(objpoints) == 0:
                print("No calibration images found!")
                return None, None, False
            
            # Calibrate camera
            ret, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
                objpoints, imgpoints, gray.shape[::-1], None, None
            )
            
            if ret:
                self.camera_matrix = camera_matrix
                self.dist_coeffs = dist_coeffs
                print("Camera calibration successful!")
                return camera_matrix, dist_coeffs, True
            else:
                return None, None, False
                
        except Exception as e:
            print(f"Error calibrating camera: {e}")
            return None, None, False
    
    def undistort_image(self, bgr_img):
        """
        Correct lens distortion using calibration parameters
        
        Args:
            bgr_img: Input distorted image
            
        Returns:
            Undistorted image
        """
        if bgr_img is None:
            return None
        
        # Check if camera_matrix and dist_coeffs have been computed
        if self.camera_matrix is None or self.dist_coeffs is None:
            print("Camera not calibrated! Please calibrate first.")
            return bgr_img
        
        # Undistort image
        undistorted = cv2.undistort(bgr_img, self.camera_matrix, self.dist_coeffs)
        return undistorted
    
    def compute_homography(self, src_points, dst_points):
        """
        Compute homography matrix from source to destination points
        
        Args:
            src_points: Source points (Nx2 array)
            dst_points: Destination points (Nx2 array)
            
        Returns:
            3x3 homography matrix or None if fails
        """
        try:
            if src_points is None or dst_points is None:
                return None
            
            if len(src_points) < 4 or len(dst_points) < 4:
                print("Need at least 4 points for homography")
                return None
            
            # Compute homography using RANSAC
            H, mask = cv2.findHomography(src_points, dst_points, cv2.RANSAC, 5.0)
            
            if H is not None:
                self.homography_matrix = H
                print("Homography computed successfully!")
                return H
            else:
                print("Failed to compute homography")
                return None
                
        except Exception as e:
            print(f"Error computing homography: {e}")
            return None
    
    def apply_perspective_transform(self, bgr_img, homography_matrix=None, output_size=None):
        """
        Apply perspective transformation to image
        
        Args:
            bgr_img: Input image
            homography_matrix: 3x3 homography matrix (uses self.homography_matrix if None)
            output_size: Output image size (width, height). If None, uses input size
            
        Returns:
            Transformed image
        """
        if bgr_img is None:
            return None
        
        # Use stored homography matrix if not provided
        if homography_matrix is None:
            if self.homography_matrix is None:
                print("No homography matrix provided or computed!")
                return bgr_img
            homography_matrix = self.homography_matrix
        
        # Use input size if output size not provided
        if output_size is None:
            output_size = (bgr_img.shape[1], bgr_img.shape[0])
        
        # Apply perspective transformation
        warped = cv2.warpPerspective(bgr_img, homography_matrix, output_size)
        return warped
    
    # =============================================================================
    # COMPLETE PROCESSING PIPELINE
    # =============================================================================
    
    def process_frame(self, bgr_img, step='all'):
        """
        Complete processing pipeline - integrates steps 1-4
        
        Args:
            bgr_img: Input image in BGR format (numpy array)
            step: Which processing step to apply
                  Options: 'step1', 'step2', 'step3', 'step4', 'all'
            
        Returns:
            tuple: (Processed image, results dict, process time in ms)
        """
        if bgr_img is None:
            raise ValueError("Input frame is None")
        
        start_time = time.perf_counter()
        results = {}
        processed_img = bgr_img.copy()
        
        # =============================================================================
        # STEP 1: Capture and Save Image (Weeks 1-2)
        # =============================================================================
        if step in ['step1', 'all']:
            capture_success = self.capture_and_save_image(bgr_img, "current_frame.jpg")
            results['step1_capture'] = capture_success
        
        # =============================================================================
        # STEP 2: Image Preprocessing Pipeline (Week 3)
        # =============================================================================
        if step in ['step2', 'all']:
            preprocess_results = self.preprocess_image(bgr_img)
            if preprocess_results:
                results['step2_preprocess'] = preprocess_results
                if step == 'step2':
                    processed_img = preprocess_results['edges']
        
        # =============================================================================
        # STEP 3: Color Segmentation & Morphology (Week 4)
        # =============================================================================
        if step in ['step3', 'all']:
            # Example: Segment red color
            lower_red = np.array([0, 100, 100])
            upper_red = np.array([10, 255, 255])
            segmentation_results = self.segment_and_morphology(bgr_img, lower_red, upper_red)
            if segmentation_results:
                results['step3_segmentation'] = segmentation_results
                if step == 'step3':
                    processed_img = segmentation_results['closed']
        
        # =============================================================================
        # STEP 4: Camera Calibration & Homography (Week 5)
        # =============================================================================
        if step in ['step4', 'all']:
            # If camera is already calibrated, undistort
            undistorted = self.undistort_image(bgr_img)
            calibration_results = {'undistorted': undistorted}
            
            # Apply perspective transform if homography exists
            if self.homography_matrix is not None:
                warped = self.apply_perspective_transform(undistorted)
                calibration_results['warped'] = warped
            
            results['step4_calibration'] = calibration_results
            if step == 'step4':
                processed_img = undistorted
        
        # =============================================================================
        # DEFAULT: Use Step 2 results for output
        # =============================================================================
        if step == 'all':
            # Default output: edge detection result
            if 'step2_preprocess' in results and 'edges' in results['step2_preprocess']:
                processed_img = results['step2_preprocess']['edges']
        
        process_time_ms = (time.perf_counter() - start_time) * 1000
        return processed_img, results, process_time_ms
    
    def preprocess(self, bgr_img):
        """
        Preprocess image (simplified version for backward compatibility)
        
        Args:
            bgr_img: Input image in BGR format
            
        Returns:
            Preprocessed image
        """
        if bgr_img is None:
            return None
        
        # Convert to grayscale
        gray = self.convert_to_grayscale(bgr_img)
        
        # Apply Gaussian filter
        filtered = self.apply_gaussian_filter(gray, kernel_size=(5, 5), sigma=1.0)
        
        # Detect edges
        edges = self.detect_edges_canny(filtered, threshold1=50, threshold2=150)
        
        return edges


