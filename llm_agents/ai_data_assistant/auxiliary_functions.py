import os
from sentence_transformers import SentenceTransformer
from pinecone import Pinecone as pinecone
from langchain_openai import OpenAI
import streamlit as st
from dotenv import load_dotenv, find_dotenv
load_dotenv(find_dotenv())



openai_refiner = OpenAI(
    api_key=os.getenv('OPENAI_API_KEY'),
    model="gpt-3.5-turbo-instruct",
    temperature=0.7,
    max_tokens=256,
    top_p=1,
    frequency_penalty=0,
    presence_penalty=0,
)
model = SentenceTransformer('all-MiniLM-L6-v2')

pc = pinecone(api_key=os.getenv('PINECONE_API_KEY'), environment='gcp-starter')
index = pc.Index(name='ai-assistant')


def find_match(input):
    input_em = model.encode(input).tolist()
    result = index.query(vector=input_em, top_k=2, include_metadata=True)
    return result['matches'][0]['metadata']['text']+"\n"+result['matches'][1]['metadata']['text']

def query_refiner(conversation, query):
    response = openai_refiner.invoke(
        input=f"Given the following user query and conversation log, formulate a question that would be the most relevant to provide the user with an answer from a knowledge base.\n\nCONVERSATION LOG: \n{conversation}\n\nQuery: {query}\n\nRefined Query:",
    )
    return response

def get_conversation_string():
    conversation_string = ""
    for i in range(len(st.session_state['responses'])-1):
        conversation_string += "Human: "+st.session_state['requests'][i] + "\n"
        conversation_string += "Bot: "+ st.session_state['responses'][i+1] + "\n"
    return conversation_string







