# Generative Adversarial Networks for Synthetic Image Generation

This repository showcases a project on generating synthetic images using Generative Adversarial Networks (GANs). The primary objective is to build, train, and evaluate a GAN model capable of producing novel images that are visually similar to a given dataset, exploring both a baseline architecture and subsequent modifications to improve generation quality.

## **Project Overview**

In the domain of computer vision, the availability of large and diverse datasets is a critical prerequisite for training high-performing deep learning models. However, data acquisition can be a significant bottleneck due to cost, time, and privacy constraints. This project addresses this challenge by employing GANs to learn the underlying distribution of a dataset and generate new, synthetic samples. This technique of data augmentation can significantly enhance the robustness and performance of other machine learning models.

The project implements a GAN from scratch using TensorFlow and Keras, trains it on a dataset of images, and evaluates the quality of the generated images using the Fréchet Inception Distance (FID) score.

## **Methodology**

The core of this project is a Generative Adversarial Network, which consists of two neural networks a Generator and a Discriminator pitted against each other in a zero-sum game.

* **Generator**: This network takes a random noise vector as input and attempts to generate a realistic image. Its goal is to produce images that are indistinguishable from real images.
* **Discriminator**: This network acts as a binary classifier, taking both real images from the dataset and fake images from the generator as input. Its goal is to correctly identify which images are real and which are fake.

Through simultaneous training, the Generator becomes progressively better at creating convincing images, while the Discriminator becomes more adept at detecting fakes.

### **Model Architecture**

#### **Baseline Model**

* **Generator**:
    * Consists of 3 convolutional layers with kernel sizes of 3x3 and a stride of 1.
    * The number of kernels for each layer are 16, 32, and 64, respectively.
    * Uses the `ReLU` activation function in the hidden layers and `Tanh` in the final output layer to produce images with pixel values in the range [-1, 1].
    * The input is a random noise vector sampled from a Gaussian (normal) distribution.

* **Discriminator**:
    * Composed of 3 convolutional layers with 3x3 kernels and a stride of 1.
    * The number of kernels for each layer are 16, 32, and 64.
    * Uses the `ReLU` activation function.
    * A final fully connected (dense) layer with a `Sigmoid` activation function outputs a probability score indicating whether the input image is real or fake.

* **Training**:
    * Both networks are trained using the **Adam** optimizer.
    * The loss function used is **Binary Crossentropy**.

#### **Model Modifications**

To improve upon the baseline, several modifications were made, including architectural changes and hyperparameter tuning. This involved experimenting with different numbers of layers, kernel sizes, and learning rates to find a more optimal configuration for generating higher-quality images.

## **Evaluation Metric: Fréchet Inception Distance (FID)**

To quantitatively assess the quality of the generated images, the **Fréchet Inception Distance (FID)** was used. FID is a standard metric for evaluating the performance of GANs. It measures the similarity between two sets of images by comparing the statistics of their feature representations from a pre-trained InceptionV3 network. A lower FID score indicates that the distribution of the generated images is closer to the distribution of the real images, suggesting higher quality and diversity.

## **Results and Analysis**

The models were trained over several epochs, and their performance was evaluated by visually inspecting the generated images and calculating the FID score.

### **Generated Image Samples**

The images below demonstrate the generator's ability to learn and reproduce the patterns from the training data over time.

**Images after 100 Epochs of Training**
<img src="img/output.png" alt="Generated Images at Epoch 100" width="600"/>

**Images after 500 Epochs of Training**
<img src="img/output2.png" alt="Generated Images at Epoch 500" width="600"/>

The results show a clear improvement in image quality and coherence as training progresses. The fine-tuned model demonstrated a superior ability to generate images with more detail and variety compared to the baseline, even if the FID score did not always reflect this perceptual improvement perfectly. This highlights the importance of combining quantitative metrics with qualitative visual assessment.

## **How to Get Started**

Follow these steps to set up and run the project on your local machine.

### **Prerequisites**

Ensure you have Python 3.x and pip installed.

### **Installation & Setup**

1.  **Clone the repository:**
    ```sh
    git clone [https://github.com/your_username/Synthetic-Image-Generation-with-GANs.git](https://github.com/your_username/Synthetic-Image-Generation-with-GANs.git)
    ```
2.  **Navigate to the project directory:**
    ```sh
    cd Synthetic-Image-Generation-with-GANs
    ```
3.  **Install the required libraries:**
    ```sh
    pip install tensorflow numpy matplotlib
    ```

### **Running the Project**

The entire workflow, from data loading to model training and image generation, is contained in the `GAN_Final.ipynb` Jupyter Notebook.

1.  **Start Jupyter Notebook:**
    ```sh
    jupyter notebook
    ```
2.  Open `GAN_Final.ipynb` and run the cells sequentially to execute the project.

## **Future Work**

While the current models show promising results, there are several avenues for future improvement:
* **Advanced Architectures**: Implementing more sophisticated GAN architectures like DCGAN (Deep Convolutional GAN) or WGAN (Wasserstein GAN) could lead to more stable training and higher-fidelity images.
* **Extended Training**: Training the models for a longer duration with more computational resources would likely yield better results.
* **Hyperparameter Optimization**: A more systematic search for optimal hyperparameters (e.g., learning rate, batch size) could further enhance performance.
