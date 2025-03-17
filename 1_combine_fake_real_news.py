import pandas as pd

df_fake = pd.read_csv("D:/Excess Data/Fake_News_Detection_New/Fake.csv")
df_fake["source"] = "Unknown"
df_fake["label"] = 1

df_true = pd.read_csv("D:\Excess Data\Fake_News_Detection_New/True.csv")
df_true["source"] = "Unknown"
df_true["label"] = 0

df = pd.concat([df_fake, df_true])

df.to_csv("D:/Excess Data/Fake_News_Detection_New/news.csv", index=False)
