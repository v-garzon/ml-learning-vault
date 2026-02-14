#!/usr/bin/env python
import sys
import warnings
import datetime

from crew import AiNews

warnings.filterwarnings("ignore", category=SyntaxWarning, module="pysbd")

# This main file is intended to be a way for you to run your
# crew locally, so refrain from adding unnecessary logic into this file.
# Replace with inputs you want to test with, it will automatically
# interpolate any tasks and agents information

def run():
    """
    Run the crew.
    """
    inputs = [
        {
        'topic': 'ai agents',
        'date': datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S'),
    },
        {
        'topic': 'openai',
        'date': datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S'),
    },
        {
        'topic': 'hugging face',
        'date': datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S'),
    }
    ]
    AiNews().crew().kickoff_for_each(inputs=inputs)

run()