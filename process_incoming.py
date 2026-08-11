import pandas as pd
import requests
import joblib
import json
from openai import OpenAI
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from config import Api_KEY

client=OpenAI(api_key=Api_KEY)

def create_embedding(text_list):
    # https://github.com/ollama/ollama/blob/main/docs/api.md#generate-embeddings
    r = requests.post("http://localhost:11434/api/embed", json={
        "model": "bge-m3",
        "input": text_list
    })

    embedding = r.json()["embeddings"] 
    return embedding

def inference(prompt):
    r = requests.post("http://localhost:11434/api/generate", json={
        # "model": "deepseek-r1",
        "model": "llama3.2",
        "prompt": prompt,
        "stream": False
    })

    response = r.json()
    print(response)
    return response

def inference_openAI(prompt):
    response = client.responses.create(
        model="gpt-5-mini",
        input=prompt
    )
    return response.output_text
    


df=joblib.load("embeddings.joblib")

incomingQuery = input("What can I find you? ")
questionEmbedding=create_embedding([incomingQuery])[0]

similarities=cosine_similarity(np.vstack(df['embedding']), [questionEmbedding]).flatten()
top_results = 3
max_indx = similarities.argsort()[::-1][0:top_results]
new_df = df.loc[max_indx] 

prompt = f'''I am teaching web development in my Sigma web development course. Here are video subtitle chunks containing video title, video number, start time in seconds, end time in seconds, the text at that time:

{new_df[["title", "number", "start", "end", "text"]].to_json(orient="records")}
---------------------------------
"{incomingQuery}"
User asked this question related to the video chunks, you have to answer in a human way (dont mention the above format, its just for you) where and how much content is taught in which video (in which video and at what timestamp) and guide the user to go to that particular video. If user asks unrelated question, tell him that you can only answer questions related to the course
'''

with open("prompt.txt", "w") as f:
    f.write(prompt)

response = inference_openAI(prompt)
print("\nAnswer:\n")
print(response)

with open("response.txt", "w",encoding="utf-8") as f:
    f.write(response)
# for index,item in new_df.iterrows():
#     print(index, item["title"], item["number"], item["text"], item["start"], item["end"])