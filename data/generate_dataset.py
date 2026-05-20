import pandas as pd
import numpy as np
import os

np.random.seed(42)

# Crop definitions with realistic parameter ranges
# Format: (crop_name, N_range, P_range, K_range, temp_range, humidity_range, ph_range, rainfall_range)
CROPS = [
    ("Rice",        (60,100), (35,60),  (35,50),  (20,27), (80,95),  (5.0,7.0),  (200,300)),
    ("Wheat",       (80,120), (40,65),  (15,30),  (15,25), (50,70),  (5.5,7.5),  (50,120)),
    ("Maize",       (60,100), (35,55),  (25,45),  (18,27), (55,75),  (5.5,7.0),  (60,110)),
    ("Cotton",      (100,150),(35,55),  (15,25),  (22,30), (60,80),  (5.5,8.0),  (50,100)),
    ("Sugarcane",   (80,120), (25,50),  (45,65),  (25,35), (70,90),  (5.0,8.5),  (150,250)),
    ("Jute",        (60,90),  (35,55),  (35,50),  (24,37), (75,90),  (5.5,7.5),  (150,250)),
    ("Coffee",      (80,120), (15,35),  (25,40),  (22,30), (50,70),  (6.0,7.0),  (100,200)),
    ("Coconut",     (15,30),  (5,15),   (25,40),  (25,35), (90,99),  (5.0,6.5),  (150,250)),
    ("Banana",      (80,120), (70,95),  (45,55),  (25,35), (75,90),  (5.5,7.0),  (100,175)),
    ("Mango",       (15,30),  (15,30),  (25,40),  (27,37), (45,65),  (5.5,7.5),  (50,100)),
    ("Grapes",      (15,30),  (120,145),(190,210), (10,30), (75,85),  (5.5,7.0),  (60,80)),
    ("Apple",       (15,30),  (120,140),(195,210), (20,25), (90,95),  (5.5,6.5),  (110,135)),
    ("Orange",      (15,25),  (5,15),   (5,15),   (15,35), (90,95),  (6.5,8.0),  (100,120)),
    ("Papaya",      (35,60),  (55,70),  (45,55),  (30,45), (90,95),  (6.5,7.5),  (140,175)),
    ("Watermelon",  (80,100), (5,15),   (45,55),  (25,30), (80,90),  (6.0,7.0),  (40,60)),
    ("Muskmelon",   (80,100), (5,15),   (45,55),  (27,32), (90,95),  (6.0,7.0),  (20,40)),
    ("Chickpea",    (30,50),  (55,75),  (75,85),  (15,22), (14,20),  (6.5,8.0),  (60,90)),
    ("Lentil",      (15,25),  (55,75),  (15,25),  (18,28), (20,45),  (5.5,8.0),  (40,55)),
    ("Pomegranate", (15,25),  (5,15),   (35,45),  (18,25), (85,92),  (5.5,7.5),  (100,120)),
    ("Mothbeans",   (18,25),  (45,60),  (15,25),  (25,32), (40,65),  (3.5,7.0),  (30,60)),
    ("Pigeonpeas",  (15,30),  (55,75),  (15,25),  (18,35), (30,65),  (4.5,8.0),  (130,165)),
    ("Kidney Beans",(15,25),  (55,75),  (15,25),  (15,22), (18,25),  (5.5,6.0),  (60,80)),
]

rows = []
SAMPLES_PER_CROP = 100

for crop, N, P, K, temp, hum, ph, rain in CROPS:
    for _ in range(SAMPLES_PER_CROP):
        rows.append({
            "nitrogen":    round(np.random.uniform(*N), 2),
            "phosphorus":  round(np.random.uniform(*P), 2),
            "potassium":   round(np.random.uniform(*K), 2),
            "temperature": round(np.random.uniform(*temp), 2),
            "humidity":    round(np.random.uniform(*hum), 2),
            "ph":          round(np.random.uniform(*ph), 2),
            "rainfall":    round(np.random.uniform(*rain), 2),
            "crop":        crop,
        })

df = pd.DataFrame(rows)
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

output_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "crop_data.csv")
df.to_csv(output_path, index=False)

print(f"Dataset created: {df.shape[0]} rows, {df.shape[1]} columns")
print(f"Crops: {df['crop'].nunique()}")
print(f"\nSample rows:")
print(df.head())
print(f"\nFeature stats:")
print(df.describe().round(2))
