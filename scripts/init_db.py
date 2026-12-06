from src.database import initialize,seed
from src.engine import active

if __name__=="__main__":
    initialize()
    seed(active())
    print("Database initialized for",active())

