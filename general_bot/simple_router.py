import sys
import os
import asyncio
from pathlib import Path

# Add parent directory to path to import config
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import SERVERS, KEYWORDS

# MCP Client imports for stdio connection
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

# -------------------------------
# Routing rules
# -------------------------------
GENERIC_PATTERNS = ["tell me about", "what is", "explain", "overview of", "meaning of"]

MEDICAL_KEYWORDS = [
    "fever", "pain", "cough", "cold", "headache",
    "vomiting", "nausea", "diarrhea", "infection",
    "fatigue", "weakness", "injury",
    "medication", "dose", "treatment", "guideline",
    "prescribed", "patient", "hospital", "care", "symptom", "monitor"
]

def route(query: str) -> str | None:
    """Route query to appropriate domain or return None for general fallback"""
    q = query.lower().strip()

    # Simple greetings don't need routing
    if q in {"hi", "hello", "hey"}:
        return None

    # Generic queries handled by general fallback
    if any(p in q for p in GENERIC_PATTERNS):
        return None

    # Check medical keywords first
    if any(word in q for word in MEDICAL_KEYWORDS):
        return "medical"

    # Check domain-specific keywords
    for domain, words in KEYWORDS.items():
        if any(word in q for word in words):
            return domain

    return None

# -------------------------------
# General fallback
# -------------------------------
def general_answer(query: str) -> str:
    """Provide general answers when no specific domain is matched"""
    q = query.lower()
    if "car insurance" in q or "auto insurance" in q:
        return (
            "Car insurance provides financial protection against accidents, "
            "theft, and third-party liability, subject to policy terms."
        )
    if "medical" in q or "health" in q:
        return (
            "Medical guidance is based on established guidelines and "
            "should be followed under professional supervision."
        )
    return (
        "I can provide information based on insurance policies or medical guidelines. "
        "Please ask a specific question related to coverage, claims, or medical treatment."
    )

# -------------------------------
# MCP Client Manager
# -------------------------------
class MCPClientManager:
    """Manages stdio connections to MCP servers"""
    
    def __init__(self):
        self.sessions = {}
        self.connections = {}
        
    async def connect(self, domain: str, script_path: str):
        """Connect to a single MCP server via stdio"""
        try:
            # Get the project root directory
            project_root = Path(__file__).parent.parent
            
            # Create server parameters for stdio connection
            server_params = StdioServerParameters(
                command="python",
                args=[str(project_root / script_path)],
                env=None
            )
            
            # Establish stdio connection using context manager
            stdio_transport = stdio_client(server_params)
            read, write = await stdio_transport.__aenter__()
            self.connections[domain] = (read, write, stdio_transport)
            
            # Create client session
            session = ClientSession(read, write)
            await session.__aenter__()
            
            # Initialize the session
            await session.initialize()
            
            self.sessions[domain] = session
            print(f"✅ Connected to {domain.title()} MCP server (stdio)")
            
        except Exception as e:
            print(f"❌ Failed to connect to {domain} server: {e}")
            raise
    
    async def call_tool(self, domain: str, tool_name: str, arguments: dict) -> str:
        """Call a tool on the specified MCP server"""
        if domain not in self.sessions:
            return f"Error: {domain} server not connected"
        
        try:
            session = self.sessions[domain]
            
            # Call the tool with proper arguments
            result = await session.call_tool(tool_name, arguments=arguments)
            
            # Extract text response from result
            if result.content and len(result.content) > 0:
                for item in result.content:
                    if hasattr(item, 'text'):
                        return item.text.strip()
                    elif isinstance(item, str):
                        return item.strip()
            
            return "No response from server"
            
        except Exception as e:
            return f"Error calling {tool_name}: {str(e)}"
    
    async def disconnect_all(self):
        """Disconnect all MCP server sessions"""
        for domain, session in self.sessions.items():
            try:
                await session.__aexit__(None, None, None)
                print(f"🔌 Disconnected from {domain} server")
            except Exception as e:
                print(f"⚠️ Error disconnecting {domain}: {e}")
        
        # Clean up stdio transports
        for domain, conn_data in self.connections.items():
            if len(conn_data) == 3:  # (read, write, transport)
                try:
                    _, _, transport = conn_data
                    await transport.__aexit__(None, None, None)
                except Exception as e:
                    print(f"⚠️ Error closing transport for {domain}: {e}")
        
        self.sessions.clear()
        self.connections.clear()

# -------------------------------
# Main async loop
# -------------------------------
async def main():
    """Main chatbot loop with MCP client connections"""
    
    # Initialize MCP client manager
    manager = MCPClientManager()
    
    print("🔌 Connecting to MCP servers via stdio...\n")
    
    # Connect to all configured servers
    server_scripts = {
        "medical": "run_medical_server.py",
        "car": "run_car_server.py"
    }
    
    for domain, script in server_scripts.items():
        try:
            await manager.connect(domain, script)
        except Exception as e:
            print(f"⚠️ Continuing without {domain} server")
    
    print("\n🤖 Multi-domain RAG chatbot ready!")
    print("💡 Type 'exit' or 'quit' to stop\n")

    try:
        while True:
            # Get user input
            question = input("You: ").strip()
            
            if not question:
                continue
                
            if question.lower() in {"exit", "quit"}:
                break

            # Route the question
            domain = route(question)
            print(f"[Router] → {domain or 'general'}")

            if domain and domain in manager.sessions:
                # Call the appropriate MCP tool
                tool_name = SERVERS[domain]["tool"]
                response = await manager.call_tool(
                    domain, 
                    tool_name, 
                    {"question": question}
                )
                print(f"Bot: {response}")
            else:
                # Use general fallback
                print(f"Bot: {general_answer(question)}")

            print()

    except KeyboardInterrupt:
        print("\n👋 Goodbye!")
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
    finally:
        # Clean up connections
        print("\n🛑 Disconnecting from servers...")
        await manager.disconnect_all()
        print("✅ Shutdown complete")

if __name__ == "__main__":
    asyncio.run(main())
