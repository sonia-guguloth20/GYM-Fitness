import torch
from transformers import (AutoTokenizer,AutoModelForCausalLM,
    Trainer,TrainingArguments,DataCollatorForLanguageModeling
)
 

model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

model = AutoModelForCausalLM.from_pretrained(
    model_name
)
import pandas as pd

data = {
    "Question": [
        "What is fitness?",
        "Why is exercise important?",
        "How many days should I work out per week?",
        "What is BMI?",
        "How do I calculate BMI?",
        "What is the ideal daily water intake?",
        "What is cardio exercise?",
        "What is strength training?",
        "How long should a workout session be?",
        "What should I eat before a workout?",
        "What should I eat after a workout?",
        "How much protein do I need daily?",
        "Can I lose weight without exercise?",
        "What are the benefits of walking?",
        "How many steps should I walk daily?",
        "What is a warm-up?",
        "Why is stretching important?",
        "What is muscle recovery?",
        "How much sleep is needed for fitness?",
        "What are healthy fats?",
        "What are carbohydrates?",
        "What are proteins?",
        "What is calorie deficit?",
        "What is calorie surplus?",
        "What is metabolism?",
        "How can I build muscle?",
        "How can I lose belly fat?",
        "What is HIIT?",
        "Can beginners lift weights?",
        "How often should I do cardio?",
        "Is running better than walking?",
        "Can I exercise every day?",
        "How much water should I drink during workouts?",
        "What causes muscle soreness?",
        "How do I reduce muscle soreness?",
        "Should I stretch before exercise?",
        "Should I stretch after exercise?",
        "What are compound exercises?",
        "What are isolation exercises?",
        "What is progressive overload?",
        "How many calories should I eat daily?",
        "Can I gain muscle and lose fat together?",
        "What foods help muscle growth?",
        "Are supplements necessary?",
        "What is whey protein?",
        "Is creatine safe?",
        "Can I work out on an empty stomach?",
        "What is intermittent fasting?",
        "How do I stay motivated?",
        "How long does it take to see results?",
        "What is body fat percentage?",
        "How do I improve endurance?",
        "What is flexibility?",
        "Can yoga improve fitness?",
        "How important is rest day?",
        "Can I train when sick?",
        "What are the signs of overtraining?",
        "How do I improve posture?",
        "What exercises strengthen the core?",
        "What is functional training?",
        "How often should I train abs?",
        "Can older adults lift weights?",
        "How much sugar is okay daily?",
        "Should I count calories?",
        "Can drinking water help weight loss?",
        "What is clean eating?",
        "How do I stay consistent?",
        "Is breakfast important?",
        "Can I eat carbs at night?",
        "What is a cheat meal?",
        "How do I increase stamina?",
        "What is mobility training?",
        "How do I avoid workout injuries?",
        "How important is hydration?",
        "Can stress affect fitness?",
        "Does sleep affect muscle growth?",
        "How long should I rest between sets?",
        "Can I build muscle at home?",
        "What equipment is needed for beginners?",
        "How often should I change my workout?",
        "What are macronutrients?",
        "What are micronutrients?",
        "Can I drink coffee before workouts?",
        "Is green tea good for weight loss?",
        "What is the best exercise for beginners?",
        "How can I improve balance?",
        "Can I lose fat by sweating?",
        "Do I need gym equipment?",
        "What is the best time to exercise?",
        "Can I work out twice a day?",
        "Should I eat before morning workouts?",
        "What are empty calories?",
        "What are healthy snacks?",
        "Can I eat after 8 PM?",
        "What is lean muscle?",
        "How can I improve grip strength?",
        "Can swimming help weight loss?",
        "Is cycling a good workout?",
        "How do I stay active at work?",
        "What is the importance of hydration after exercise?",
        "Can meditation improve fitness?",
        "How do I start my fitness journey?"
    ],

    "Answer": [
        "Fitness is the ability to perform daily activities with energy and good health.",
        "Exercise improves physical and mental health.",
        "Aim for 3-5 workout days per week.",
        "BMI measures body weight relative to height.",
        "BMI = Weight (kg) / Height² (m²).",
        "Around 2-3 liters depending on activity level.",
        "Cardio improves heart and lung health.",
        "Strength training builds muscles and bones.",
        "30-60 minutes is recommended.",
        "Eat light carbohydrates and protein.",
        "Consume protein and carbs after exercise.",
        "Around 0.8-2.2 g per kg body weight.",
        "Yes, but exercise improves results.",
        "Walking improves heart health and burns calories.",
        "About 8,000-10,000 steps daily.",
        "Warm-up prepares muscles for exercise.",
        "Stretching improves flexibility.",
        "Recovery allows muscles to repair and grow.",
        "7-9 hours of sleep is ideal.",
        "Healthy fats support hormones and heart health.",
        "Carbs are the body's main energy source.",
        "Proteins repair and build muscles.",
        "Eating fewer calories than you burn.",
        "Eating more calories than you burn.",
        "Metabolism converts food into energy.",
        "Lift weights and eat enough protein.",
        "Combine diet and regular exercise.",
        "HIIT means High-Intensity Interval Training.",
        "Yes, with proper guidance.",
        "2-5 times weekly depending on goals.",
        "Both are beneficial based on your goals.",
        "Yes, but include rest or light days.",
        "Drink small amounts regularly.",
        "Tiny muscle tears from exercise.",
        "Rest, hydration, stretching, and nutrition help.",
        "Dynamic stretching is recommended.",
        "Static stretching helps recovery.",
        "They work multiple muscle groups.",
        "They target a single muscle.",
        "Gradually increase workout difficulty.",
        "Depends on age, weight, and goals.",
        "Yes, with proper nutrition and training.",
        "Eggs, chicken, fish, beans, and dairy.",
        "No, a balanced diet is enough for most.",
        "A fast-digesting protein supplement.",
        "Yes, when used correctly.",
        "Yes, if it feels comfortable.",
        "A pattern of timed eating.",
        "Set realistic goals and track progress.",
        "Usually within 6-12 weeks.",
        "The percentage of fat in your body.",
        "Practice cardio regularly.",
        "Flexibility is joint movement range.",
        "Yes, yoga improves flexibility and balance.",
        "Rest prevents injuries and aids recovery.",
        "Light exercise only if symptoms are mild.",
        "Fatigue, soreness, poor performance.",
        "Strengthen your back and core.",
        "Planks and leg raises are excellent.",
        "Training movements used in daily life.",
        "2-3 times weekly.",
        "Yes, under supervision.",
        "Limit added sugar intake.",
        "It helps with weight management.",
        "Yes, it can reduce hunger.",
        "Eat mostly whole, unprocessed foods.",
        "Create a realistic routine.",
        "It depends on your daily needs.",
        "Yes, in moderation.",
        "An occasional high-calorie meal.",
        "Practice regular cardio.",
        "Mobility improves joint movement.",
        "Use proper technique and warm up.",
        "Hydration improves performance.",
        "Yes, stress can affect recovery.",
        "Yes, sleep is essential.",
        "30-90 seconds depending on goals.",
        "Yes, using bodyweight exercises.",
        "Resistance bands and dumbbells are enough.",
        "Every 6-8 weeks.",
        "Protein, carbs, and fats.",
        "Vitamins and minerals.",
        "Yes, in moderation.",
        "It may slightly support fat loss.",
        "Walking is excellent.",
        "Practice balance exercises.",
        "No, sweating is water loss.",
        "No, bodyweight workouts also work.",
        "Whenever you can stay consistent.",
        "Yes, if recovery is adequate.",
        "A light snack is recommended.",
        "Foods with calories but little nutrition.",
        "Fruits, nuts, and yogurt.",
        "Yes, total daily calories matter more.",
        "Muscle with low body fat.",
        "Use farmer's carries and dead hangs.",
        "Yes, swimming burns calories effectively.",
        "Yes, it improves endurance.",
        "Take regular walking breaks.",
        "It replaces fluids lost through sweat.",
        "Yes, it reduces stress.",
        "Start with simple goals and stay consistent."
    ]
}

df = pd.DataFrame(data)

print(df)
from datasets import load_dataset

df.to_json("train_data.json",orient="records",indent=4)
dataset=load_dataset("json",data_files="train_data.json")
print(dataset)
def formatting(data):
       return {
                "text":f"""#### Question:{data["Question"]}
                 #### Answer:{data["Answer"]}"""
               }
dataset=dataset["train"].map(formatting)
print(dataset)

tokenizer=AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token=tokenizer.eos_token
def tokenize(prompt):
  result=tokenizer(prompt["text"],padding="max_length",
                   truncation=True,
                   max_length=128)
  result["labels"]=result["input_ids"].copy()
  return result
dataset=dataset.map(tokenize)
print(dataset)

data_collator=DataCollatorForLanguageModeling(
    tokenizer=tokenizer,mlm=False
)

training_args=TrainingArguments(
    output_dir="./outputs",
    num_train_epochs=3,
    per_device_train_batch_size=1,
    learning_rate=2e-4,
    logging_steps=1,
    save_strategy="epoch",
    fp16=True
)

trainer=Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
    data_collator=data_collator
)
trainer.train()

model.save_pretrained("tinyllama_adapter")
tokenizer.save_pretrained("tinyllama_adapter")

device=next(model.parameters()).device
prompt="""#### Question:
What is fitness?

#### Answer:
"""
inputs=tokenizer(prompt,return_tensors="pt")
inputs={k: v.to(device) for k,v in inputs.items()}
with torch.no_grad():
  output=model.generate(**inputs,max_new_tokens=100)
print(tokenizer.decode(output[0],skip_special_tokens=True))