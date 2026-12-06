import pandas as pd

education_mapping = {
    'Preschool': 0,
    '1st-4th': 1,
    '5th-6th': 1,
    '7th-8th': 2,
    '9th': 2,
    '10th': 3,
    '11th': 3,
    '12th': 3,
    'HS-grad': 3,
    'Some-college': 4,
    'Assoc-voc': 5,
    'Assoc-acdm': 5,
    'Bachelors': 6,
    'Masters': 7,
    'Prof-school': 7,
    'Doctorate': 7
}

def preprocess_input(input_data, feature_columns):

    df = pd.DataFrame([input_data])

    # Remove whitespace
    for col in df.select_dtypes(include='object').columns:
        df[col] = df[col].str.strip()

    # Handle unknown categories
    for col in ['Workclass', 'Occupation']:
        df[col] = df[col].replace('?', 'Other')

    # Education mapping
    df['Education_Group_Num'] = (
        df['Education'].map(education_mapping)
    )

    if df['Education_Group_Num'].isna().any():
        raise ValueError("Invalid education category")

    # Drop original education column
    df = df.drop(columns=['Education'])

    # One Hot Encoding
    df = pd.get_dummies(df, dtype=int)

    # Align features with training data
    df = df.reindex(
        columns=feature_columns,
        fill_value=0
    )

    return df
