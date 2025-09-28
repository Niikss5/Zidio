def data_health_check(df):
    missing_values = df.isnull().sum()
    missing_values_summary = missing_values[missing_values > 0]  # Only show columns with missing values
    return {
        "Total Rows": len(df),
        "Missing Values (Total)": int(df.isnull().sum().sum()),
        "Missing Values by Column": missing_values_summary.to_dict(),  # Detailed missing values
        "Duplicate Rows": int(df.duplicated().sum()),
        "Start Date": str(df.index.min()),
        "End Date": str(df.index.max()),
        "Is Data Empty?": df.empty,
        "Data Types": df.dtypes.to_dict(),  # Data types of each column
        "Basic Statistics": df.describe(include='all').to_dict()  # Basic statistics for numerical columns
    }