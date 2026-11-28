"""Train a 2D CNN on the shared OpenMIC log-Mel features."""
from src.model.train.trainLstm import main


if __name__ == "__main__":
    main("CNN")
