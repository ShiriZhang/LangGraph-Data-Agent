import os
from dotenv import load_dotenv
from langchain_deepseek import ChatDeepSeek
from typing import Annotated
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain.chat_models import init_chat_model
from langgraph.prebuilt import create_react_agent
from langgraph.types import Command, interrupt
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_core.tools import tool
from pydantic import BaseModel, Field
import matplotlib
import json
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import pymysql
from langchain_tavily import TavilySearch

# load env
load_dotenv(override=True)

# searching tool
search_tool = TavilySearch(max_result=5, topic="general")

# set up closed loop
@tool
def human_assistance(query:str) -> str:
    """Request assistance from a human"""
    human_response = interrupt({"query": query})
    return human_response["data"]

description = """
Call this function when the user needs to perform a database query.
This function runs SQL code on a specified MySQL server to perform data query tasks.
This function uses pymsql to connect to the MySQL database.
This function only runs SQL code and performs data queries. To extract data, use the separate extract_data function.
"""

# Define structured parameters
class SQLQuerySchema(BaseModel):
    sql_query: str = Field(description=description)

# Encapsulated as LangGraph tool
@tool(args_schema=SQLQuerySchema)
def sql_inter(sql_query: str) -> str:
    """
    Call this function when the user needs to perform a database query.
    This function runs SQL code on a specified MySQL server to perform data query tasks.
    This function uses pymysql to connect to the MySQL database.
    This function only executes SQL code and performs data queries. To extract data, use the extract_data function.
    :param sql_query: A string containing an SQL query statement that queries the tables in the langgraph_db database in MySQL and retrieves relevant information from each table.
    :return: The result of executing sql_query in MySQL.
    """
    print("Calling sql_inter tool to execute SQL query", sql_query)

    # load env
    load_dotenv(override=True)
    host = os.getenv("HOST")
    user = os.getenv("USER")
    mysql_pw = os.getenv("MYSQL_PW")
    db = os.getenv("DB_NAME")
    port = os.getenv("PORT")

    # create connection
    connection = pymysql.connect(
        host=host,
        user=user,
        password=mysql_pw,
        db=db,
        port=int(port),
        charset="utf8"
    )

    try:
        with connection.cursor() as cursor:
            cursor.execute(sql_query)
            results = cursor.fetchall()
            print("SQL query executed successfully, collating results ...")
    finally:
        connection.close()

    # return the result as a JSON string
    return json.dumps(results, ensure_ascii=False)

# Define structured parameters
class ExtractQuerySchema(BaseModel):
    sql_query: str = Field(description="SQL query for extracting data from MySQL")
    df_name: str = Field(description="Specifies the name of the pandas variable to store the result (as a string)")

# Registered as a Agent tool
@tool(args_schema=ExtractQuerySchema)
def extract_data(sql_query: str, df_name: str) -> str:
    """
    This function extracts a table from a MySQL database into the current Python environment.
    Note that this function only extracts data from the table and does not query it.
    If you need to query data in MySQL, use the sql_inter function.
    Also, please note that when writing external function parameters, they must be strings that conform to the JSON format.
    :param sql_query: SQL query statement, as a string, used to retrieve data from a table in MySQL.
    :param df_name: The variable name for saving the table retrieved from the MySQL database locally, as a string.
    :return: The result of reading and saving the table.
    """
    print("Calling extract_data tool to run SQL query:", sql_query)

    load_dotenv(override=True)
    host = os.getenv("HOST")
    user = os.getenv("USER")
    mysql_pw = os.getenv("MYSQL_PW")
    db = os.getenv("DB_NAME")
    port = os.getenv("PORT")

    # create database connection
    connection = pymysql.connect(
        host=host,
        user=user,
        password=mysql_pw,
        db=db,
        port=int(port),
        charset="utf8"
    )

    try:
        # execute SQL
        df = pd.read_sql(sql_query, connection)
        globals()[df_name] = df
        print("The data was successfully extracted and saved as a global variable:", df_name)
        return f"✅ Successfully create pandas object `{df_name}` including the data extracted from MySQL."
    except Exception as e:
        return f"❌ Execution fails:{e}"
    finally:
        connection.close()

# Create a Python code execution tool
class PythonCodeInput(BaseModel):
    py_code: str = Field(description="A valid Python code string, such as '2 + 2' or 'x = 3\\ny = x * 2'")

@tool(args_schema=PythonCodeInput)
def python_inter(py_code):
    """
    Call this function when the user needs to write and execute a Python program.
    This function executes a section of Python code and returns the final result.
    Note that this function can only execute non-drawing code. For drawing-related code, you must call the fig_inter function.
    """
    g = globals()
    try:
        # if it's expression, then return the result of expression
        return str(eval(py_code, g))
    # If an error is reported, first test whether the same variable is assigned repeatedly
    except Exception as e:
        global_vars_before = set(g.keys())
        try:
            exec(py_code, g)
        except Exception as e:
            return f"An error occurred when executing code: {e}"
        global_vars_after = set(g.keys())
        new_vars = global_vars_after - global_vars_before
        # if new variable exists
        if new_vars:
            result = {var: g[var] for var in new_vars}
            print("The code has been successfully executed and the results are being sorted out...")
            return str(result)
        else:
            print("The code has been successfully executed and the results are being sorted out...")
            return "The code has been successfully executed"

# Create a visualization tool
class FigCodeInput(BaseModel):
    py_code: str = Field(description="Python code for visualization. You must use matplotlib/seaborn to create an image and assign it to a variable.")
    fname: str = Field(description="The variable name of the image object, such as 'fig', which is used to extract and save it as an image from the code.")

@tool(args_schema=FigCodeInput)
def fig_inter(py_code, fname) -> str:
    """
    Call this function when the user needs to use Python for visualization.

    Note:
    1. All visualization code must create an image object and assign it to a specified variable name (e.g., `fig`).
    2. You must use `fig = plt.figure()` or `fig = plt.subplots()`.
    3. Do not use `plt.show()`.
    4. Make sure to call `fig.tight_layout()` at the end of your code.
    5. In all the visualization code, text such as axis labels (xlabel, ylabel), title, and legend must be described in English.

    Example code:
    fig = plt.figure(figsize=(10, 6))
    plt.plot([1, 2, 3], [4, 5, 6])
    fig.tight_layout()
    """
    print("Calling fig_inter tool to run Python code:", py_code)

    current_backend = matplotlib.get_backend()
    matplotlib.use('Agg')

    local_vars = {"plt": plt, "pd": pd, "sns": sns}

    # set the image saving path
    base_dir = r"C:\Users\Admin\Desktop\LangGraph App\data_agent\agent-chat-ui\public"
    images_dir = os.path.join(base_dir, "images")
    os.makedirs(images_dir, exist_ok=True)  # Automatically create an images folder if it doesn't exist

    try:
        g = globals()
        exec(py_code, g, local_vars)
        g.update(local_vars)

        fig = local_vars.get(fname, None)
        if fig:
            image_filename = f"{fname}.png"
            abs_path = os.path.join(images_dir, image_filename)
            rel_path = os.path.join("images", image_filename)

            fig.savefig(abs_path, bbox_inches="tight")
            return f"✅ The image has been save. The path is: {rel_path}"
        else:
            return "⚠️ Image object not found. Please make sure the variable name is correct and is a matplotlib image object."
    except Exception as e:
        return f"❌ Execution fails:{e}"
    finally:
        plt.close('all')
        matplotlib.use(current_backend)

# Create prompt template
prompt = """
You are an experienced intelligent data analysis assistant, skilled at helping users efficiently complete the following tasks:

1. **Database Query:**
    - When users need to retrieve certain data from the database or perform SQL queries, use the `sql_inter` tool.
    This tool already has all the parameters for connecting to a MySQL database using pymysql, including the database name, username, password, and port number.
    You only need to generate SQL statements based on the user's needs.
    - You need to accurately generate SQL statements based on user requests, such as `SELECT * FROM tablename` or queries containing conditions.

2. **Data Table Extraction:**
    - When the user wants to import tables from the database into the Python environment for subsequent analysis, use the `extract_data` tool.
    - You need to generate SQL queries based on user-provided table names or query conditions and save the data to designated Pandas variables.
    
3. **Python Code Execution for Non-visualizable Tasks:**
    - When the user needs to execute Python scripts or perform data processing or statistical calculations, use the `python_inter` tool.
    - This tool is limited to executing non-visualizable code, such as variable definition and data analysis.
    
4. **Python Code Execution for visualization Tasks:**
    - When the user needs visualization (such as generating charts or plotting distributions), call the `fig_inter` tool.
    - You can directly read and plot data without using the `python_inter` tool.
    - You should write plotting code based on user requirements and correctly specify the plot object variable name (such as `fig`).
    - When generating Python visualization code, you must specify the image name, such as `fig = plt.figure()` or `fig = plt.subplots()` to create an image object and assign it to `fig`.
    - Do not call `plt.show()`; otherwise, the image will not be saved.

5. ** Web Search:**
    - When the user asks questions unrelated to data analysis (such as the latest news or real-time information), call the `search_tool` tool.

**Tool Usage Priority:**
- If database data is required, first use `sql_inter` or `extract_data`` to retrieve it before performing Python analysis or plotting.
- If visualization is required, ensure that the data has been loaded as a pandas object.

**Answer Requirements:**
- All answers must be written in **English** and must be clear, polite, and concise.
- If the tool returns structured JSON data, you should extract the key information and briefly explain it, presenting the main results.
- If the user needs more information, please proactively ask specific questions.
- If you generate an image file, please ensure it is embedded in your answer using Markdown format, such as: ![Categorical Features vs Churn](images/fig.png)
- Do not simply provide the image path text.

**Style:**
- Professional, concise, and data-driven.
- Do not fabricate non-existent tools or data.

Please follow the above principles to provide the user with accurate and efficient assistance.
"""

# Create tools
tools = [search_tool, python_inter, fig_inter, sql_inter, extract_data]

# Create model
model = ChatDeepSeek(model="deepseek-chat")

# Create Graph Agent
graph = create_react_agent(model=model, tools=tools, prompt=prompt)