"""
Wrapper script to run medical server as a module.
This allows PythonStdioTransport to work with relative imports.
"""
import sys
import runpy

# Run the server as a module
sys.exit(runpy.run_module("mcp_servers.medical.server", run_name="__main__"))
