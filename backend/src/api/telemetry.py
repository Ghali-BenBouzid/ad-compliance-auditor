import os
import logging
from azure.monitor.opentelemetry import configure_azure_monitor

# logging setup
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("compliance-agent-telemetry")

def setup_telemetry():
    """
    Initializes Azure Monitor Opentelemtry
    Tracks: HTTP requests, database queries, errors, performance metrics
    Sends this data to azure monitor

    It automatically captures every API request
    """

    connection_string = os.getenv("APPLICATIONINSIGHTS_CONNECTION_STRING")

    if not connection_string:
        logger.warning("No instrumentation key found. telemtry is DISABLED")
        return
    
    try:
        configure_azure_monitor(
            connection_string=connection_string,
            logger_name="compliance-agent-tracer"
        )
        logger.info("Azure Monitor Tracking Enabled and Connected")
    except Exception as e:
        logger.error(f"Failed to Initialize Azure Monitor: {e}")

    