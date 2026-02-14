# Import required libraries
import os

import streamlit as st
import pandas as pd
import matplotlib

from langchain_openai import OpenAI
from langchain_experimental.agents.agent_toolkits import create_pandas_dataframe_agent
from dotenv import load_dotenv, find_dotenv

from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain, SimpleSequentialChain, SequentialChain
from langchain_experimental.agents.agent_toolkits import create_python_agent
from langchain_experimental.tools.python.tool import PythonREPLTool
from langchain.agents.agent_types import AgentType
from langchain.utilities.wikipedia import WikipediaAPIWrapper

from langchain_openai import ChatOpenAI
from langchain.chains import ConversationChain
from langchain.chains.conversation.memory import ConversationBufferWindowMemory
from langchain.prompts import (
    SystemMessagePromptTemplate,
    HumanMessagePromptTemplate,
    ChatPromptTemplate,
    MessagesPlaceholder
)
from streamlit_chat import message
from auxiliary_functions import *




# Load environment variables
load_dotenv(find_dotenv())

# Title
st.title("AI Assistant for Data Science")

# Welcoming message
st.write("Hello, I am an AI assistant for Data Science. I can help you with Exploratory Data Analysis (EDA).")

# Explanation sidebar
with st.sidebar:
    st.write('*Your Data Science Adventure Begins with an CSV File.*')  # italics `*`
    st.caption('''**You may already know that every exciting data science journey starts with a dataset.    
    That's why I'd love for you to upload a CSV file.
    Once we have your data in hand, we'll dive into understanding it and have some fun exploring it.
    Then, we'll work together to shape your business challenge into a data science framework.
    I'll introduce you to the coolest machine learning models, and we'll use them to tackle your problem. Sounds fun right?**
    ''')    # bold `**`

    st.divider()

    st.caption('<p style="text-align: center;">Made with ❤️ by <a href="https://github.com/v-garzon">Victor Garzon</a></p>', unsafe_allow_html=True)

# Initialize the key in session state
if 'clicked' not in st.session_state:
    st.session_state.clicked = {1: False}

# Function to update the value in session state
def clicked(button):
    st.session_state.clicked[button] = True

st.button("Let's get started!", on_click=clicked, args=(1,))


# Main

if st.session_state.clicked[1]:
    tab1, tab2 = st.tabs(["Data Analysis and Data Science", "ChatBox"])
    with tab1:
        user_csv = st.file_uploader("Upload your CSV file", type=["csv"])
    
        if user_csv is not None:
            user_csv.seek(0)
            df = pd.read_csv(user_csv, low_memory=False)
    
            # LLM model
            llm = OpenAI(temperature=0)
    
            # Function sidebar
            @st.cache_data
            def steps_eda():
                return llm('What are the steps of EDA (1-2 lines by point; only 6 steps)')
            
            @st.cache_data
            def data_science_framing():
                data_science_framing = llm('Write a couple of paragraphs about the importance of framing a business problem into a data science problem.')
                return data_science_framing
    
            @st.cache_data
            def algorithm_selection():
                algorithm_selection = llm('Write a couple of paragraphs about the importance of selecting the right machine learning algorithm for a data science problem.')
                return algorithm_selection
    
            # Pandas agent
            pandas_agent = create_pandas_dataframe_agent(llm, df, verbose=True)
    
            # Functions main
            @st.cache_data
            def function_agent():
                st.write("**Data Overview**")
                st.write("The first rows of your dataset look like this:")
                st.write(df.head())
                st.write("**Data Cleaning**")
                columns_df = pandas_agent.run("What are the meaning of the columns?")
                st.write(columns_df)
                missing_values = pandas_agent.run("How many missing values does this dataframe have? Start the answer with 'There are'")
                st.write(missing_values)
                duplicates = pandas_agent.run("Are there any duplicate values and if so where?")
                st.write(duplicates)
                st.write("**Data Summarisation**")
                st.write(df.describe())
                correlation_analysis = pandas_agent.run("Calculate correlations between numerical variables to identify potential relationships.")
                st.write(correlation_analysis)
                outliers = pandas_agent.run("Identify outliers in the data that may be erroneous or that may have a significant impact on the analysis.")
                st.write(outliers)
                new_features = pandas_agent.run("What new features would be interesting to create?.")
                st.write(new_features)
                return
    
            @st.cache_data
            def function_question_variable(variable):
                st.line_chart(df, y=[variable])
                summary_statistics = pandas_agent.run(f"Give me a summary of the statistics of {variable}")
                st.write(summary_statistics)
                normality = pandas_agent.run(f"Check for normality or specific distribution shapes of {variable}")
                st.write(normality)
                outliers = pandas_agent.run(f"Assess the presence of outliers of {variable}")
                st.write(outliers)
                trends = pandas_agent.run(f"Analyse trends, seasonality, and cyclic patterns of {variable}")
                st.write(trends)
                missing_values = pandas_agent.run(f"Determine the extent of missing values of {variable}")
                st.write(missing_values)
                return
            
            @st.cache_data
            def function_question_dataframe(question):
                dataframe_info = pandas_agent.run(question)
                st.write(dataframe_info)
                return
    
            @st.cache_resource
            def wiki(prompt):
                wiki = WikipediaAPIWrapper()
                return wiki.run(prompt)
            
            @st.cache_data
            def templates():
                data_problem_template = PromptTemplate(
                    input_variables=["business_problem"],
                    template='Convert the following business problem into a data science problem: {business_problem}'
                )
                model_selection_template = PromptTemplate(
                    input_variables=["data_problem", "wikipedia_research"],
                    template='Give a list of machine learning algorithms that are suitable to solve this problem: {data_problem}, while using this Wikipedia research; {wikipedia_research}.'
                )
                return data_problem_template, model_selection_template
            
            def chains():
                data_problem_chain = LLMChain(llm=llm, prompt=templates()[0], output_key='data_problem', verbose=True)
                model_selection_chain = LLMChain(llm=llm, prompt=templates()[1], output_key='model_selection', verbose=True)
                sequential_chain = SequentialChain(
                    chains=[data_problem_chain, model_selection_chain],
                    input_variables=['business_problem', 'wikipedia_research'],
                    output_variables=['data_problem', 'model_selection'],
                    verbose=True)
                return sequential_chain
    
            @st.cache_data
            def chains_output(prompt, wiki_research):
                sequential_chain = chains()
                response = sequential_chain.invoke({'business_problem': prompt,
                                                    'wikipedia_research': wiki_research})
                return response['data_problem'], response['model_selection']
    
            @st.cache_data
            def list_to_selectbox(model_selection_output: str) -> list:
                algorithms_lines = model_selection_output.split('\n')
                algorithms = [line.split('. ')[-1] for line in algorithms_lines if line.split('. ')[-1] != '']
                algorithms.insert(0, 'Select an algorithm')
                return algorithms
            
            @st.cache_resource
            def python_agent():
                agent = create_python_agent(
                    llm=llm,
                    tool=PythonREPLTool(),
                    verbose=True,
                    agent_type=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
                    handle_parsing_errors=True,
                )
                agent.max_execution_time = 30
                agent.max_iterations = 200
                return agent
            
            @st.cache_data
            def python_solution(my_data_problem, selected_algorithm, user_csv):
                solution = python_agent().run(
                    f"""Write a Python script to solve this: {my_data_problem}, using this algorithm: {selected_algorithm}, using this as your dataset: {user_csv}; and return the solution.
                    """,
                    )
                return solution
    
    
            # Main
            st.header('Exploratory data analysis')
            st.subheader('General information about the dataset')
    
            with st.sidebar:
                with st.expander('What are the steps of EDA'):
                    st.write(steps_eda())
    
            function_agent()
    
            st.subheader('Variable of study')
            user_question_variable = st.text_input('What variable are you interested in?')
    
            if user_question_variable is not None and user_question_variable != "":
                function_question_variable(user_question_variable)
    
                st.subheader('Further study')
    
            if user_question_variable:
                user_question_dataframe = st.text_input("Is there anything else you would like to know about your dataframe?")
                if user_question_dataframe is not None and user_question_dataframe not in ["", "no", 'No']:
                    function_question_dataframe(user_question_dataframe)
                if user_question_dataframe in ['no', 'No']:
                    st.write("")
    
                    if user_question_dataframe:
                        st.divider()
                        st.header('Data Science Problem')
                        st.write("Now that we have a solid grasp of the data at hand and a clear understanding of the variable we intend to investigate, it's important that we reframe our business problem into a data science problem.")
    
                        prompt = st.text_area('What is the business problem you are trying to solve?')
    
                        with st.sidebar:
                            with st.expander('The importance of framing a business problem into a data science problem'):
                                st.caption(data_science_framing())
    
                        if prompt:
                            wiki_research = wiki(prompt)
                            my_data_problem, my_model_selection = chains_output(prompt, wiki_research)
                            
                            st.write(f"**Data Science Problem:** {my_data_problem}")
                            st.write(f"**Model Selection:** {my_model_selection}")
    
                            with st.sidebar:
                                with st.expander('Is one algorithm better than another?'):
                                    st.caption(algorithm_selection())
                    
    
                            formatted_algorithms = list_to_selectbox(my_model_selection)
                            selected_algorithm = st.selectbox('Select a machine learning algorithm', formatted_algorithms)
                            if selected_algorithm is not None and selected_algorithm != 'Select an algorithm':
                                st.subheader('Solution')
                                st.write(selected_algorithm)
                                solution = python_solution(my_data_problem, selected_algorithm, user_csv)
                                st.write(solution)
    
                    # I would like to know what the Volume of twitter stock market is going to be the first of january in 2025
    
    
    with tab2:
        st.header("ChatBox")
        st.write("🤖 Welcome to the AI Assistant ChatBox!") 
        st.write("Got burning questions about your data science problem or need help navigating the intricacies of your project? You're in the right place! Our chatbot is geared up to assist you with insights, advice, and solutions. Just type in your queries, and let's unravel the mysteries of your data together! 🔍💻")

        st.write("")

        if 'responses' not in st.session_state:
            st.session_state['responses'] = ["How can I assist you?"]
        if 'requests' not in st.session_state:
            st.session_state['requests'] = []

        llm = ChatOpenAI(model="gpt-3.5-turbo", api_key=os.getenv("OPENAI_API_KEY"))

        if 'buffer_memory' not in st.session_state:
            st.session_state.buffer_memory = ConversationBufferWindowMemory(k=3, return_messages=True)

        system_message_template = SystemMessagePromptTemplate.from_template(template="""Answer the question as truthfully as possible using the provided context, 
and if the answer is not contained within the text below, say 'I don't know'""")
        human_message_template = HumanMessagePromptTemplate.from_template(template="{input}")
        chat_prompt_template = ChatPromptTemplate.from_messages(
            [system_message_template, MessagesPlaceholder(variable_name='history'), human_message_template]
        )

        conversation = ConversationChain(
            llm=llm,
            prompt=chat_prompt_template,
            output_key='response',
            memory=st.session_state.buffer_memory,
            verbose=True
        )

        response_container = st.container()
        text_container = st.container()

        with text_container:
            query = st.text_input("Hello! How can I assist you today?", key="input")
            if query:
                with st.spinner("thinking..."):
                    conversation_string = get_conversation_string()
                    refined_query = query_refiner(query, conversation_string)
                    st.subheader("Refined Query:")
                    st.write(refined_query)
                    context = find_match(refined_query)
                    response = conversation.predict(input=f"Context:\n {context} \n\n Query: {query}")
                    st.session_state.requests.append(query)
                    st.session_state.responses.append(response)

        with response_container:
            if st.session_state['responses']:
                for i in range(len(st.session_state['responses'])):
                    message(st.session_state['responses'][i], key=str(i))
                    if i < len(st.session_state['requests']):
                        message(st.session_state['requests'][i], key=str(i)+'_user', is_user=True)