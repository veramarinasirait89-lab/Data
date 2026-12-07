import pandas as pd

education_mapping = {
    'TK': 0,
    'SD': 1,
    'SMP': 2,
    'SMA': 3,
    'Some College': 4,
    'Diploma': 5,
    'Sarjana': 6,
    'Pascasarjana': 7
}

def preprocess_input(input_data, feature_columns):

    df = pd.DataFrame([input_data])

    # Remove whitespace
    for col in df.select_dtypes(include='object').columns:
        df[col] = df[col].str.strip()

    # Handle unknown categories
    for col in ['Workclass', 'Occupation']:
        df[col] = df[col].replace('?', 'Other')

    # Education encoding
    df['Education_Group_Num'] = (
        df['Education'].map(education_mapping)
    )

    if df['Education_Group_Num'].isna().any():
        raise ValueError("Invalid education category")

    # Drop original education column
    df = df.drop(columns=['Education'])

    # One Hot Encoding
    df = pd.get_dummies(df, dtype=int)

    # Validate input categories
    if set(df.columns) - set(feature_columns):
        raise ValueError("Unexpected input category")

    # Align features with training data
    df = df.reindex(
        columns=feature_columns,
        fill_value=0
    )

    return df
