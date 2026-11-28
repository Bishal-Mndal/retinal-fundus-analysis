# Retinal Fundus Image Analysis

🚀 **Live Demo:** 
[Open Retinal Fundus Analysis](https://retinal-fundus-analysis-kfnf9dmycqg9qfnzmjtpu6.streamlit.app/)

An experimental deep-learning application for retinal
fundus image enhancement and diabetic retinopathy
lesion segmentation.

## 1. Introduction

Diabetic Retinopathy is an eye condition that can affect people
who have diabetes. It damages the small blood vessels inside
the retina and can lead to vision problems if it is not detected
and managed early.

This project is developed to study how deep learning can be
used to identify and highlight different types of lesions
present in retinal fundus images.

The system takes a retinal image as input and uses a trained
deep learning model to predict the possible locations of
different retinal lesions.

This is an academic project developed for learning and
demonstration purposes.

## 2. Project Objectives

The main objectives of this project are:

- To process and analyse retinal fundus images.
- To use deep learning for retinal lesion segmentation.
- To identify four different types of retinal lesions.
- To display the predicted lesion areas on the original image.
- To calculate basic statistics about the detected regions.
- To develop a simple web application where users can upload
  images and view the model's results.

## 3. Technologies Used

The following technologies and libraries are used:

- Python: Main programming language.
- PyTorch: Used to build, train and run the deep learning model.
- ResNet34 U-Net: Deep learning architecture used for
  retinal lesion segmentation.
- Streamlit: Used to create the web application.
- OpenCV: Used for image processing.
- NumPy: Used for numerical calculations.
- Matplotlib: Used to display images and results.
- Pandas: Used for handling data and result tables.

## 4. Lesions Identified by the System

The model is designed to predict four types of retinal lesions.

### A. Microaneurysms

These are small changes in the retinal blood vessels.
They are often considered early signs of diabetic retinopathy.

### B. Haemorrhages

These are areas of bleeding inside the retina caused by
damage to small blood vessels.

### C. Hard Exudates

These are yellowish deposits that can appear in the retina
because of fluid and protein leakage from blood vessels.

### D. Soft Exudates

These are also known as cotton-wool spots.
They appear as pale areas caused by damage to the retinal
nerve fibre layer.

## 5. How the System Works

The application follows these basic steps:

1. The user uploads a retinal fundus image.
2. The image is resized to the required model input size.
3. The processed image is passed to the trained model.
4. The model predicts the possible locations of four lesion
   categories.
5. Detection thresholds are applied to the predictions.
6. The predicted regions are displayed using different colours.
7. The application calculates lesion statistics.
8. The user can download the analysis results.

## 6. Deep Learning Model

This project uses a ResNet34 U-Net architecture.

ResNet34 is used as the feature extraction part of the model.
It helps the network learn important visual features from
the retinal images.

U-Net is used for image segmentation. It helps identify
the location of different objects or regions in an image.

The model produces four output channels, one for each
lesion category.

The trained model is exported as a TorchScript file
so that it can be loaded separately by the application.

## 7. Application Features

The Streamlit application provides the following features:

- Upload retinal fundus images.
- View the original uploaded image.
- Generate predicted lesion segmentation maps.
- Display different lesion categories using separate colours.
- Change detection thresholds using sliders.
- View the number of predicted pixels.
- View the percentage of image area covered by each lesion.
- View mean prediction probabilities.
- Download the analysis results.

## 8. Project Folder Structure

The main application folder contains:

    streamlit_app/
        app.py
        config.json
        retinal_model.ts
        README.md
        .gitignore

File descriptions:

- app.py: Contains the code for the Streamlit application.
- config.json: Stores model configuration and settings.
- retinal_model.ts: Contains the exported trained model.
- README.md: Contains project information and instructions.
- .gitignore: Prevents unnecessary and private files from
  being uploaded to GitHub.

## 9. How to Run the Project

First, install Python and the required libraries.

Install the main dependencies using:

    pip install streamlit torch torchvision
    pip install opencv-python numpy matplotlib pandas pillow

After installing the dependencies, open a terminal
inside the project folder.

Run the following command:

    streamlit run app.py

The application will open in your web browser.

Make sure that app.py, config.json and retinal_model.ts
are present in the same application folder.

## 10. Current Limitations

Although the application is working, the model still has
some limitations.

- The segmentation accuracy is not yet satisfactory.
- Some small lesions may not be detected correctly.
- The model may produce incorrect predictions.
- Performance can change depending on image quality.
- The training dataset is limited.
- The model has not been tested for clinical use.

The results should only be considered experimental.
This application must not be used for actual medical
diagnosis or treatment.

## 11. Future Improvements

There are several improvements that can be made in the future:

1. Train the model using a larger and more diverse dataset.
2. Improve the detection of small retinal lesions.
3. Use better data augmentation techniques.
4. Improve the model's segmentation performance.
5. Test the model using additional independent datasets.
6. Reduce false predictions.
7. Improve the speed of image processing.
8. Develop a more advanced user interface.
9. Explore more advanced deep learning architectures.

## 12. Conclusion

This project demonstrates how deep learning can be used
for retinal image analysis and lesion segmentation.

It combines image processing, deep learning and web
application development into one working system.

The application allows users to upload retinal images,
view predicted lesion regions and understand the results
through simple visualizations and statistics.

The current version is an academic prototype.
Further training, testing and improvements are required
before the model can achieve reliable performance.

## 13. Academic Disclaimer

This project has been developed for educational and
academic research purposes only.

The predictions are experimental and are not medically
validated. They should not be used to make medical
decisions.

## 14. References & Acknowledgements

This project uses publicly available retinal imaging datasets and open-source tools. We acknowledge the original dataset creators and developers whose work supported this project.

### 1. Datasets

- **IDRiD (Indian Diabetic Retinopathy Image Dataset)**  
  Used for diabetic retinopathy lesion segmentation, including microaneurysms, haemorrhages, hard exudates and soft exudates.  
  Dataset: https://idrid.grand-challenge.org/Data/  
  Reference: Porwal et al. (2018), *Indian Diabetic Retinopathy Image Dataset (IDRiD): A Database for Diabetic Retinopathy Screening Research*.  
  https://doi.org/10.3390/data3030025

- **DRIVE (Digital Retinal Images for Vessel Extraction)**  
  Used for retinal blood-vessel segmentation.  
  Dataset: https://drive.grand-challenge.org/  
  Reference: Staal et al. (2004), *Ridge-Based Vessel Segmentation in Color Images of the Retina*.  
  https://doi.org/10.1109/TMI.2004.825627

### 2. Reference Implementation

- **Retinal DR Detection – AYMENsl25**  
  https://github.com/AYMENsl25/Retinal-dr-detection  
  This repository was used as a reference during project development. Original authors and licensing terms are acknowledged.

### 3. Technologies and Libraries

- Python – https://www.python.org/
- PyTorch – https://pytorch.org/
- OpenCV – https://opencv.org/
- NumPy – https://numpy.org/
- Matplotlib – https://matplotlib.org/
- scikit-image – https://scikit-image.org/
- scikit-learn – https://scikit-learn.org/
- Streamlit – https://streamlit.io/
- Google Colab – https://colab.research.google.com/

### 4. Acknowledgement

We sincerely acknowledge the researchers and institutions responsible for making retinal imaging datasets and research resources publicly available. Their contributions support academic research and experimentation in medical image analysis.

This project is developed for academic and educational purposes and is not intended to replace professional medical diagnosis.
