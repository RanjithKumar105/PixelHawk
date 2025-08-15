Real-Time Face and Object Detection using MobileNetSSD & Haar Cascade

This project performs real-time object detection and face detection using OpenCV, MobileNetSSD, and Haarcascade classifiers. It captures video from a webcam, detects multiple objects, and highlights faces in real-time.

📌 Features

Detects faces using Haar Cascade Classifier.

Detects 20+ object categories using MobileNetSSD.

Displays detection labels and bounding boxes.

Closes when you press Q or click the close button.

🖼 Example Detections

Faces

Person

Car

Dog

Laptop

Smartphone

Many more from the MobileNetSSD class list.

⚙️ Requirements

Install the dependencies before running:

pip install opencv-python numpy


ou also need the MobileNetSSD model files:

MobileNetSSD_deploy.prototxt.txt

MobileNetSSD_deploy.caffemodel

Download them from:

Caffe Model

▶️ Usage

Clone the repository:

git clone https://github.com/yourusername/repo-name.git
cd repo-name

Place the model files in the same directory as the script.

Run the script:

🛑 Exit

Press Q or close the window to stop the program.

📜 License

This project is open-source. Feel free to modify and improve.
