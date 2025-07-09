from typing import TypedDict, Annotated, List, Dict, Any
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from strands import Agent
from strands_tools import http_request, file_read, file_write
from strands.models.openai import OpenAIModel
import os

model = OpenAIModel(
    client_args={
        "api_key": os.getenv("OPENAI_API_KEY"),
    },
    # **model_config
    model_id="gpt-4.1-nano",
    params={
        "max_tokens": 1000,
        "temperature": 0.7,
    }
)

# Define the state schema
class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages]
    current_task: str
    research_data: Dict[str, Any]
    analysis_complete: bool
    final_report: str

# Initialize Strands Agents for different specialized tasks
research_agent = Agent(
    system_prompt="""You are a research specialist. Your job is to gather 
    information from web sources and APIs. Focus on finding accurate, 
    up-to-date information relevant to the user's query.""",
    tools=[http_request],
    model=model
)

analysis_agent = Agent(
    system_prompt="""You are a data analyst. You receive research data 
    and perform deep analysis, identifying patterns, trends, and insights. 
    Provide structured analysis with clear conclusions.""",
    tools=[file_read, file_write],
    model=model
)

report_agent = Agent(
    system_prompt="""You are a report writer. You take analysis results 
    and create comprehensive, well-structured reports. Format your output 
    in markdown with clear sections and actionable recommendations.""",
    tools=[file_read, file_write],
    model=model
)

# LangGraph node functions that use Strands Agents
async def research_node(state: AgentState) -> AgentState:
    """Research node using Strands Agent"""
    print("🔍 Starting research phase...")
    
    # Get the latest user message
    user_query = state["messages"][-1].content
    
    # Use Strands research agent asynchronously
    research_prompt = f"""
    Research the following topic thoroughly:
    {user_query}
    
    Please gather information from reliable sources and provide:
    1. Key facts and statistics
    2. Recent developments
    3. Expert opinions or analysis
    4. Relevant data points
    
    Format your response as structured data that can be easily processed.
    """
    
    research_result = research_agent(research_prompt)
    
    return {
        **state,
        "messages": [AIMessage(content=f"Research completed: {research_result}")],
        "research_data": {"raw_research": research_result},
        "current_task": "research_complete"
    }

async def analysis_node(state: AgentState) -> AgentState:
    """Analysis node using Strands Agent"""
    print("📊 Starting analysis phase...")
    
    research_data = state["research_data"]["raw_research"]
    
    analysis_prompt = f"""
    Analyze the following research data:
    
    {research_data}
    
    Provide a comprehensive analysis including:
    1. Key insights and patterns
    2. Strengths and weaknesses
    3. Opportunities and threats
    4. Data-driven conclusions
    5. Recommendations for next steps
    
    Structure your analysis clearly with supporting evidence.
    """
    
    analysis_result = analysis_agent(analysis_prompt)
    
    return {
        **state,
        "messages": [AIMessage(content=f"Analysis completed: {analysis_result}")],
        "research_data": {
            **state["research_data"],
            "analysis": analysis_result
        },
        "analysis_complete": True,
        "current_task": "analysis_complete"
    }

async def report_node(state: AgentState) -> AgentState:
    """Report generation node using Strands Agent"""
    print("📝 Starting report generation...")
    
    research_data = state["research_data"]["raw_research"]
    analysis_data = state["research_data"]["analysis"]
    
    report_prompt = f"""
    Create a comprehensive report based on the following research and analysis:
    
    RESEARCH DATA:
    {research_data}
    
    ANALYSIS:
    {analysis_data}
    
    Generate a professional report with:
    1. Executive Summary
    2. Key Findings
    3. Detailed Analysis
    4. Recommendations
    5. Conclusion
    
    Format in markdown and save as a file named 'research_report.md'.
    """
    
    final_report = report_agent(report_prompt)
    
    return {
        **state,
        "messages": [AIMessage(content=f"Report generated: {final_report}")],
        "final_report": final_report,
        "current_task": "complete"
    }

def should_continue(state: AgentState) -> str:
    """Routing function to determine next step"""
    current_task = state.get("current_task", "")
    
    if current_task == "research_complete":
        return "analyze"
    elif current_task == "analysis_complete":
        return "report"
    elif current_task == "complete":
        return END
    else:
        return "research"

# Build the LangGraph workflow
def make_graph():
    workflow = StateGraph(AgentState)
    
    # Add nodes with async support
    workflow.add_node("research", research_node)
    workflow.add_node("analyze", analysis_node)
    workflow.add_node("report", report_node)
    
    # Set entry point
    workflow.set_entry_point("research")
    
    # Add conditional edges
    workflow.add_conditional_edges(
        "research",
        should_continue,
        {
            "analyze": "analyze",
            END: END
        }
    )
    
    workflow.add_conditional_edges(
        "analyze",
        should_continue,
        {
            "report": "report",
            END: END
        }
    )
    
    workflow.add_conditional_edges(
        "report",
        should_continue,
        {
            END: END
        }
    )
    
    # Compile with async support
    return workflow.compile()
