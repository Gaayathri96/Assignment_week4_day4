import os
from datetime import date

from crewai import Agent, Crew, Process, Task
from crewai_tools import SerperDevTool
from dotenv import load_dotenv

# Read both keys from environment variables (a local .env file is loaded if present)
load_dotenv()
OPENAI_API_KEY = os.environ["OPENAI_API_KEY"]
SERPER_API_KEY = os.environ["SERPER_API_KEY"]

today = date.today().strftime("%B %d, %Y")

# --- Agents ---
researcher = Agent(
    role="Tech News Researcher",
    goal=f"Find the top 3 tech news stories published today, {today}.",
    backstory="A tech journalist who scans the web every morning and only reports today's biggest stories.",
    tools=[SerperDevTool(search_type="news")],  # news search returns the latest articles
    verbose=True,
)

writer = Agent(
    role="Newsletter Writer",
    goal="Turn the researcher's 3 stories into a 5-line newsletter.",
    backstory="A writer who cannot search the web and works only from the research handed to them.",
    tools=[],
    verbose=True,
)


# --- Tasks ---
research_task = Task(
    description=(
        f"Search the web for the top 3 tech news stories of today, {today}. "
        "The search tool already returns the latest news, so do NOT put the date in your queries. "
        "Search topics such as 'AI', 'Nvidia', 'Apple', 'Google', 'Microsoft', 'semiconductors', 'cybersecurity'. "
        "Results dated 'X hours ago' count as today's news. Skip deals, shopping and puzzle articles, "
        "and pick the 3 most important real tech stories from the last 24 hours."
    ),
    expected_output="Exactly 3 tech news stories from today, each with a headline, a short summary and its source.",
    agent=researcher,
)

write_task = Task(
    description="Using only the 3 stories from the researcher, write a newsletter.",
    expected_output=(
        "Exactly 5 lines, no more and no less, no blank lines, in this format:\n"
        "Tech in 5 lines\n"
        "1. <first story, one line>\n"
        "2. <second story, one line>\n"
        "3. <third story, one line>\n"
        "Why it matters: <one line>"
    ),
    agent=writer,
    context=[research_task],  # pass the Researcher's result into the Writer's task
)

# --- Crew ---
crew = Crew(
    agents=[researcher, writer],
    tasks=[research_task, write_task],
    process=Process.sequential,
    verbose=True,
)

result = crew.kickoff()

print("\n[Researcher] searching the web... 3 stories found")
print("[Writer] drafting the newsletter...")
print("\n".join(line for line in result.raw.splitlines() if line.strip()))
