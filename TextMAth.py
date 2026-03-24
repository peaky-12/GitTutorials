import streamlit as st
from langchain_groq import ChatGroq
from langchain_classic.chains import LLMMathChain, LLMChain
from langchain_classic.prompts import PromptTemplate
from langchain_community.utilities import WikipediaAPIWrapper
from langchain_classic.agents.agent_types import AgentType
from langchain_classic.agents import Tool, initialize_agent
from langchain_classic.callbacks import StreamlitCallbackHandler
import os

## Set up the Streamlit app
st.set_page_config(page_title="Text To Math Problem Solver And Data Search Assistant", page_icon="🧮")
st.title("Text To Math Problem Solver Using Google Gemma 2 / Llama")

# Get API Key securely from the sidebar
groq_api_key = st.sidebar.text_input(label="Groq API Key", type="password")

if not groq_api_key:
    st.info("Please add your Groq API key to continue")
    st.stop()

llm = ChatGroq(model="openai/gpt-oss-120b", groq_api_key=groq_api_key)


## Initializing the tools
wikipedia_wrapper = WikipediaAPIWrapper()
wikipedia_tool = Tool(
    name="Wikipedia",
    func=wikipedia_wrapper.run,
    description="A tool for searching the Internet to find the various information on the topics mentioned"
)

## Initialize the Math tool
# FIX 1: Add a strict prompt with FEW-SHOT EXAMPLES so the LLM outputs ONLY the expression
strict_math_prompt = """You are a strict mathematical expression generator. Your ONLY job is to output a single mathematical expression that can be evaluated by Python's `numexpr` library.

CRITICAL INSTRUCTIONS:
- NEVER write Python code (no `import`, no variables).
- NEVER write explanations or conversational text.
- ALWAYS wrap your expression in a ```text code block.

EXAMPLE 1:
Question: What is 5 plus 7 multiplied by 3?
```text
5 + (7 * 3)
```

EXAMPLE 2:
Question: I have 5 bananas and 7 grapes. I eat 2 bananas and give away 3 grapes. Then I buy a dozen apples and 50 berries.
```text
(5 - 2) + (7 - 3) + 12 + 50
```

Now, strictly follow the format above for the following question:
Question: {question}
"""
math_prompt_template = PromptTemplate(
    input_variables=["question"],
    template=strict_math_prompt
)

math_chain = LLMMathChain.from_llm(llm=llm, prompt=math_prompt_template)
calculator = Tool(
    name="Calculator",
    func=math_chain.run,
    description="A tool for answering math related questions. Only input mathematical expression needs to be provided"
)

prompt = """
You are an agent tasked for solving users mathematical question. Logically arrive at the solution and provide a detailed explanation
and display it point wise for the question below
Question:{question}
Answer:
"""

prompt_template = PromptTemplate(
    input_variables=["question"],
    template=prompt
)

## Combine all the tools into chain
chain = LLMChain(llm=llm, prompt=prompt_template)

reasoning_tool = Tool(
    name="Reasoning tool",
    func=chain.run,
    description="A tool for answering logic-based and reasoning questions."
)

## Initialize the agents
assistant_agent = initialize_agent(
    tools=[wikipedia_tool, calculator, reasoning_tool],
    llm=llm,
    agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
    verbose=False,
    handle_parsing_errors=True
)

if "messages" not in st.session_state:
    st.session_state["messages"] = [
        {"role": "assistant", "content": "Hi, I'm a Math chatbot who can answer all your maths questions"}
    ]

for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg['content'])

## Let's start the interaction
default_question = "I have 5 bananas and 7 grapes. I eat 2 bananas and give away 3 grapes. Then I buy a dozen apples and 2 packs of blueberries. Each pack of blueberries contains 25 berries. How many total pieces of fruit do I have at the end?"
question = st.text_area("Enter your question:", default_question)

if st.button("find my answer"):
    if question:
        with st.spinner("Generate response.."):
            st.session_state.messages.append({"role": "user", "content": question})
            st.chat_message("user").write(question)

            st_cb = StreamlitCallbackHandler(st.container(), expand_new_thoughts=False)
            
            # FIX 2: Pass `question` (string) instead of `st.session_state.messages` (list)
            try:
                response = assistant_agent.run(question, callbacks=[st_cb])
                st.session_state.messages.append({'role': 'assistant', "content": response})
                st.write('### Response:')
                st.success(response)
            except Exception as e:
                st.error(f"An error occurred: {str(e)}")

    else:
        st.warning("Please enter the question")