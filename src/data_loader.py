import os
import pandas as pd
from sklearn.model_selection import train_test_split
from src.utils import setup_logging

logger = setup_logging()

class DataLoader:
    """
    Handles ingestion of raw student performance data, logs datasets statistics,
    and splits the dataset into training and testing partitions.
    """
    def __init__(self, raw_data_path: str = "data/raw/student_performance_dataset.csv"):
        self.raw_data_path = raw_data_path
        self.df = None

    def load_data(self) -> pd.DataFrame:
        """
        Loads the CSV dataset from disk.
        
        Returns:
            pd.DataFrame: The loaded raw dataframe.
        """
        logger.info("Loading raw dataset from %s", self.raw_data_path)
        if not os.path.exists(self.raw_data_path):
            logger.error("Dataset file not found at %s", self.raw_data_path)
            raise FileNotFoundError(f"Dataset file not found at {self.raw_data_path}")
            
        self.df = pd.read_csv(self.raw_data_path)
        logger.info("Dataset loaded successfully with shape: %s", self.df.shape)
        return self.df

    def log_diagnostics(self) -> None:
        """
        Performs data diagnostics and writes the statistics and data structure to the logs.
        """
        if self.df is None:
            self.load_data()
            
        logger.info("=== DATA DIAGNOSTICS ===")
        logger.info("Dataset columns: %s", list(self.df.columns))
        logger.info("Dataset shape: %s", self.df.shape)
        logger.info("First 3 rows:\n%s", self.df.head(3).to_string())
        logger.info("Last 3 rows:\n%s", self.df.tail(3).to_string())
        
        # Check data types
        dtypes_str = "\n".join([f" - {col}: {dtype}" for col, dtype in self.df.dtypes.items()])
        logger.info("Data types:\n%s", dtypes_str)
        
        # Check missing values
        missing = self.df.isnull().sum()
        missing_str = "\n".join([f" - {col}: {count}" for col, count in missing.items()])
        logger.info("Missing values count per column:\n%s", missing_str)
        
        # Check duplicates
        duplicate_count = self.df.duplicated().sum()
        logger.info("Total exact duplicate rows: %d", duplicate_count)
        
        # Count of unique student IDs vs total records
        total_students = len(self.df)
        unique_students = self.df["Student_ID"].nunique()
        logger.info("Total student records: %d (Unique Student_IDs: %d)", total_students, unique_students)
        
        # Categorical columns unique values
        categorical_cols = self.df.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            if col != 'Student_ID':
                unique_vals = self.df[col].unique()
                logger.info("Unique values for categorical column '%s': %s", col, list(unique_vals))
                
        # Descriptive statistics
        logger.info("Descriptive statistics for numerical variables:\n%s", self.df.describe().to_string())

    def split_and_save(self, test_size: float = 0.2, random_state: int = 42, 
                       output_dir: str = "data/processed") -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Splits dataset into train/test subsets and saves them to csv.
        
        Args:
            test_size (float): Proportion of dataset to include in the test split.
            random_state (int): Seed used by the random number generator.
            output_dir (str): Directory where the splits will be saved.
            
        Returns:
            tuple[pd.DataFrame, pd.DataFrame]: Training and testing dataframes.
        """
        if self.df is None:
            self.load_data()
            
        os.makedirs(output_dir, exist_ok=True)
        
        # Drop exact duplicates before train/test split to prevent data leakage
        logger.info("Dropping exact duplicates before splitting to prevent data leakage")
        df_unique = self.df.drop_duplicates()
        logger.info("Shape before duplicate drop: %s, shape after: %s", self.df.shape, df_unique.shape)
        
        logger.info("Splitting dataset into train (%d%%) and test (%d%%) sets", int((1 - test_size) * 100), int(test_size * 100))
        train_df, test_df = train_test_split(df_unique, test_size=test_size, random_state=random_state)
        
        train_path = os.path.join(output_dir, "train_raw.csv")
        test_path = os.path.join(output_dir, "test_raw.csv")
        
        train_df.to_csv(train_path, index=False)
        test_df.to_csv(test_path, index=False)
        
        logger.info("Saved raw train split to %s (shape: %s)", train_path, train_df.shape)
        logger.info("Saved raw test split to %s (shape: %s)", test_path, test_df.shape)
        
        return train_df, test_df

if __name__ == "__main__":
    loader = DataLoader()
    loader.load_data()
    loader.log_diagnostics()
    loader.split_and_save()
