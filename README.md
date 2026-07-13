# 🏋️ Gym & Fitness Assistant using TinyLlama

An AI-powered **Gym & Fitness Assistant** built by fine-tuning the **TinyLlama-1.1B-Chat** model on a custom dataset of fitness-related questions and answers. The project enables the model to answer common fitness, nutrition, and workout queries using Hugging Face Transformers.

---

## 📌 Project Overview

This project demonstrates how to:

- Create a custom Question-Answer dataset using Pandas.
- Convert the dataset into JSON format.
- Load the dataset using Hugging Face Datasets.
- Tokenize the data using TinyLlama Tokenizer.
- Fine-tune the TinyLlama language model.
- Save the trained model for inference.
- Generate answers to fitness-related questions.

---

## 🚀 Features

- ✅ 100 Gym & Fitness Questions and Answers
- ✅ Custom Dataset Creation
- ✅ Fine-tuning TinyLlama
- ✅ Hugging Face Transformers
- ✅ Automatic Tokenization
- ✅ Model Training using Trainer API
- ✅ Text Generation for Fitness Queries
- ✅ Easy to Extend with More Data

---

## 🛠️ Tech Stack

- Python
- Pandas
- PyTorch
- Hugging Face Transformers
- Hugging Face Datasets
- TinyLlama-1.1B-Chat-v1.0

---

## 📂 Project Structure

```
Gym-Fitness-Assistant/
│
├── train.py                 # Main training script
├── train_data.json          # Generated dataset
├── outputs/                 # Training checkpoints
├── tinyllama_adapter/       # Saved fine-tuned model
├── README.md
└── requirements.txt
```

---

## 📊 Dataset

The dataset contains **100 fitness-related Question-Answer pairs** covering topics such as:

- Fitness Basics
- BMI
- Nutrition
- Protein
- Weight Loss
- Muscle Gain
- Cardio
- Strength Training
- Yoga
- Hydration
- Sleep
- Recovery
- Supplements
- Healthy Diet
- Workout Planning

Example:

**Question**

```
What is fitness?
```

**Answer**

```
Fitness is the ability to perform daily activities with energy and good health.
```

---

## ⚙️ Installation

Clone the repository

```bash
git clone https://github.com/your-username/Gym-Fitness-Assistant.git
```

Move into the project

```bash
cd Gym-Fitness-Assistant
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

## 📦 Required Libraries

```text
torch
transformers
datasets
pandas
accelerate
```

Install manually

```bash
pip install torch transformers datasets pandas accelerate
```

---

## ▶️ Run the Project

Execute

```bash
python train.py
```

The script will:

1. Create the dataset
2. Convert it to JSON
3. Load the dataset
4. Tokenize the data
5. Fine-tune TinyLlama
6. Save the trained model
7. Generate sample responses

---

## 💡 Sample Output

**Input**

```
What is fitness?
```

**Output**

```
Fitness is the ability to perform daily activities with energy and good health.
```

---

## 📈 Future Improvements

- Increase dataset to 5,000+ QA pairs
- Add workout recommendation system
- Nutrition and calorie calculator
- Voice-based fitness assistant
- Web interface using Streamlit
- REST API using FastAPI
- Fine-tune using LoRA (PEFT)
- Deploy on Hugging Face Spaces
- Mobile application integration

---

## 🎯 Learning Outcomes

This project demonstrates knowledge of:

- Large Language Models (LLMs)
- NLP
- Dataset Preparation
- Transformer Models
- Fine-tuning
- Text Generation
- Hugging Face Ecosystem
- PyTorch

---

## 🤝 Contributing

Contributions are welcome!

Feel free to fork the repository, improve the dataset, or add new features.

---

## 📜 License

This project is released under the MIT License.

---

## 👩‍💻 Author

**Sonia Guguloth**

B.Tech (CSE - AIML)

Passionate about AI, Machine Learning, and Large Language Models.

---

⭐ If you found this project useful, consider giving it a **Star** on GitHub!
