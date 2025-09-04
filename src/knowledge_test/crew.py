from crewai import Agent, Crew, Process, Task
from crewai.project import CrewBase, agent, crew, task
from crewai.agents.agent_builder.base_agent import BaseAgent
from typing import List
from crewai import LLM
from crewai.knowledge.source.text_file_knowledge_source import TextFileKnowledgeSource
from pathlib import Path
import os
import glob
from crewai.knowledge.source.crew_docling_source import CrewDoclingSource
# If you want to run a snippet of code before or after the crew starts,
# you can use the @before_kickoff and @after_kickoff decorators
# https://docs.crewai.com/concepts/crews#example-crew-class-with-decorators

# Import Azure credentials
from azure.identity import DefaultAzureCredential, get_bearer_token_provider
from openai import AzureOpenAI

class OpenAIEmbeddingFunction:
    """Azure OpenAI embedding function compatible with CrewAI"""
    
    def __init__(self):
        # Get Azure AD token for authentication
        token = DefaultAzureCredential().get_token("https://cognitiveservices.azure.com/.default")
        self.client = AzureOpenAI(
            azure_endpoint="https://ct-enterprisechat-api.azure-api.net",
            api_key=token.token,
            api_version="2024-02-01"
        )
        self.deployment = "text-embedding-3-small"
    
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed multiple documents"""
        if not texts:
            return []
        response = self.client.embeddings.create(
            model=self.deployment,
            input=texts
        )
        return [d.embedding for d in response.data]
    
    def embed_query(self, text: str) -> list[float]:
        """Embed a single query"""
        response = self.client.embeddings.create(
            model=self.deployment,
            input=text
        )
        return response.data[0].embedding
    
    def __call__(self, input_texts):
        """Make the class callable for different CrewAI interfaces"""
        if isinstance(input_texts, str):
            return self.embed_query(input_texts)
        elif isinstance(input_texts, list):
            return self.embed_documents(input_texts)
        else:
            raise ValueError("Input must be string or list of strings")

def get_azure_llm():
    """Create Azure OpenAI LLM with proper authentication"""
    token_provider = get_bearer_token_provider(
        DefaultAzureCredential(), "api://ailab/Model.Access"
    )

    llm = LLM(
        model="azure/gpt-4o",
        api_base="https://ct-enterprisechat-api.azure-api.net/",
        api_version="2024-10-01-preview",
        azure_ad_token_provider=token_provider
    )

    # Pring the values of the llm object
    # print(f"LLM Model: {print_llm_fields(llm)}")
    
    return llm

@CrewBase
class KnowledgeTest():
    """KnowledgeTest crew"""

    agents: List[BaseAgent]
    tasks: List[Task]

    # class written by Claude
    class AzureEmbeddingsAdapter:
        """Custom embedder that uses Azure OpenAI with DefaultAzureCredential"""
        def __init__(self, endpoint: str, deployment: str):
            # Get Azure AD token for authentication
            token = DefaultAzureCredential().get_token("https://ct-enterprisechat-api.azure-api.net/")
            self.client = AzureOpenAI(
                azure_endpoint=endpoint,
                api_key=token.token,
                api_version="2024-02-01"
            )
            self.deployment = deployment

        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            """Embed multiple documents"""
            response = self.client.embeddings.create(
                model=self.deployment,
                input=texts
            )
            return [d.embedding for d in response.data]

        def embed_query(self, text: str) -> list[float]:
            """Embed a single query"""
            response = self.client.embeddings.create(
                model=self.deployment,
                input=text
            )
            return response.data[0].embedding
        
        def get(self, key, default=None):
            """Provide dict-like interface for CrewAI compatibility"""
            if hasattr(self, key):
                return getattr(self, key)
            return default

    def create_azure_embeddings(self):
            from langchain_openai.embeddings import AzureOpenAIEmbeddings
            
            return AzureOpenAIEmbeddings(
                openai_api_version="2024-02-01", # Replace with your API version
                azure_endpoint="https://ct-enterprisechat-api.azure-api.net/", # Replace with your endpoint
                azure_ad_token=DefaultAzureCredential().get_token("api://ailab/Model.Access").token, # Replace with your Azure AD token
                model="azure/text-embedding-3-large" # Replace with your embedding model
            )
    
    # knowledge_dir = Path(__file__).resolve().parents[2] / 'knowledge'
    
    # knowledge_files = [
    #      str(f.relative_to(Path(__file__).resolve().parents[2] / 'knowledge'))
    #      for f in knowledge_dir.glob("*")
    #      if f.is_file()
    # ]

    # knowledge_files = knowledge_files[:1]

    # print(knowledge_files)

    # gold_standards_source = CrewDoclingSource(
    #     name="GoldStandardProposals",
    #     file_paths=knowledge_files,
    #     # metadata={"title": "GoldStandardProposals", "source": "report.pdf"}
    # )

    # Learn more about YAML configuration files here:
    # Agents: https://docs.crewai.com/concepts/agents#yaml-configuration-recommended
    # Tasks: https://docs.crewai.com/concepts/tasks#yaml-configuration-recommended
    
    # If you would like to add tools to your agents, you can learn more about it here:
    # https://docs.crewai.com/concepts/agents#agent-tools
    @agent
    def researcher(self) -> Agent:
        
        return Agent(
            config=self.agents_config['researcher'], # type: ignore[index]
            verbose=True,
            llm=get_azure_llm(),
        )

    @agent
    def reporting_analyst(self) -> Agent:
        return Agent(
            config=self.agents_config['reporting_analyst'], # type: ignore[index]
            verbose=True,
            llm=get_azure_llm()
        )

    # To learn more about structured task outputs,
    # task dependencies, and task callbacks, check out the documentation:
    # https://docs.crewai.com/concepts/tasks#overview-of-a-task
    @task
    def research_task(self) -> Task:
        return Task(
            config=self.tasks_config['research_task'], # type: ignore[index]
        )

    @task
    def reporting_task(self) -> Task:
        return Task(
            config=self.tasks_config['reporting_task'], # type: ignore[index]
            output_file='report.md'
        )

    @crew
    def crew(self) -> Crew:
        """Creates the KnowledgeTest crew"""
        # To learn how to add knowledge sources to your crew, check out the documentation:
        # https://docs.crewai.com/concepts/knowledge#what-is-knowledge

        text_source = TextFileKnowledgeSource(
            file_paths=["user_preference.txt"]
        )

        token_provider = get_bearer_token_provider(
            DefaultAzureCredential(), "api://ailab/Model.Access"
        )

        return Crew(
            agents=self.agents, # Automatically created by the @agent decorator
            tasks=self.tasks, # Automatically created by the @task decorator
            process=Process.sequential,
            verbose=True,
            knowledge_sources=[text_source],
            # embedder={
            #     "provider": "custom",
            #     "config": self.AzureEmbeddingsAdapter(
            #         endpoint="https://ct-enterprisechat-api.azure-api.net",
            #         deployment="text-embedding-3-small"
            #     )
            # }
            embedder={
                "provider": "custom",
                "config": self.create_azure_embeddings()
            }
            # embedder={
            #     "provider": "custom",
            #     "config": {
            #         "model": "azure/text-embedding-3-large",
            #         "api_base": "https://ct-enterprisechat-api.azure-api.net/",
            #         "api_version": "2024-02-01",
            #         "azure_ad_token_provider": token_provider
            #     }
            # }
            # process=Process.hierarchical, # In case you wanna use that instead https://docs.crewai.com/how-to/Hierarchical/
        )


import json

def print_llm_fields(llm):
    try:
        # Try to get the object's __dict__ (most common for custom classes)
        llm_dict = vars(llm)
    except TypeError:
        # Fallback: build a dict from public attributes
        llm_dict = {k: getattr(llm, k) for k in dir(llm) if not k.startswith('_') and not callable(getattr(llm, k))}
    print(json.dumps(llm_dict, indent=2, default=str))