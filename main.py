'''
# Run this in the terminal to install required packages
!pip install flask tensorflow keras numpy matplotlib reportlab
'''

from flask import Flask, render_template, request, send_from_directory
import tensorflow as tf
from keras.preprocessing.image import load_img, img_to_array
import numpy as np
import os
import matplotlib.pyplot as plt
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import letter
from reportlab.lib.utils import ImageReader
from datetime import datetime

# Initialize Flask app
app = Flask(__name__)

# Load the trained model
model = tf.keras.models.load_model(r'finalmodel\models\models (1).h5')  # FIXED PATH
IMAGE_SIZE = 128

# Class labels
class_labels = ['pituitary', 'glioma', 'notumor', 'meningioma']

# Define the uploads folder
UPLOAD_FOLDER = './uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Function to predict tumor type
def detect_and_display(image_path, model):
    try:
        IMAGE_SIZE = 128
        img = load_img(image_path, target_size=(IMAGE_SIZE, IMAGE_SIZE))
        img_array = img_to_array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        predictions = model.predict(img_array)
        predicted_class_index = np.argmax(predictions)
        confidence_score = np.max(predictions, axis=1)[0]

        if class_labels[predicted_class_index] == 'notumor':
            result = "No Tumor", confidence_score
        else:
            result = f"Tumor: {class_labels[predicted_class_index]}", confidence_score
            
        plt.imshow(load_img(image_path))
        plt.axis('off')
        plt.title(f"{result[0]} (Confidence: {confidence_score*100:.2f}%)")
        plt.show()
        return result
    except Exception as e:
        print(f"Error processing the image: {e}")
        return None, 0.0
    
image_path = r'sample_mri_images\Te-me_0024.jpg'
detect_and_display(image_path, model)

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        file = request.files.get('file')

        if file:
            file_location = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
            file.save(file_location)

            result, confidence = predict_tumor(file_location)

            return render_template(
                'templates\index.html',
                result=result,
                confidence=f"{confidence*100:.2f}%",
                file_path=f'/uploads/{file.filename}'
            )

    return render_template(r'templates\index.html', result=None)

@app.route('/uploads/<filename>')
def get_uploaded_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

if __name__ == '__main__':
    app.run(debug=True)
    
@app.route('/download_report')
def download_report():
    result = request.args.get('result')
    confidence = request.args.get('confidence')
    image_path = request.args.get('image')

    pdf_path = "report.pdf"

    c = canvas.Canvas(pdf_path, pagesize=letter)
    c.setFont("Helvetica-Bold", 22)
    c.drawCentredString(300, 760, "MRI Tumor Detection Report")

    c.setFont("Helvetica", 14)
    c.drawString(40, 720, f"Prediction: {result}")
    c.drawString(40, 700, f"Confidence: {confidence}")
    c.drawString(40, 680, "Date: " + datetime.now().strftime("%d-%m-%Y %H:%M"))

    # Insert MRI image
    if image_path:
        try:
            c.drawImage(ImageReader(image_path), 40, 420, width=250, height=250)
        except:
            pass

    c.save()
    return send_from_directory(".", "report.pdf", as_attachment=True)