# AI Expense Categorizer - Made by [Your Name]
# Entry-level ML project for E2M Solutions assessment
# Uses Streamlit + Groq LLM + Pandas for expense categorization

import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime
import json
from groq import Groq
import plotly.express as px

# Page setup
st.set_page_config(page_title="AI Expense Categorizer", layout="wide")
st.title("🤖 AI Expense Categorizer")
st.write("Upload CSV -> Auto categorize -> Find anomalies -> See reports")

# List of categories - I chose common business expense types
categories_list = [
    'Travel', 'Meals', 'Software', 'Utilities', 'Office Supplies',
    'Marketing', 'Subscriptions', 'Equipment', 'Professional Services',
    'Bank Fees', 'Uncategorized'
]

# LLM prompt - tell AI what to do with each expense
llm_prompt = """
Classify this expense into ONE category from: {cat_list}
Description: "{desc}"
Rules:
1. Uber, Ola = Travel
2. Swiggy, Starbucks = Meals  
3. Google, AWS = Software
4. Return ONLY JSON: {{"category": "Travel", "confidence": 0.95}}
"""

# Function to check if CSV file is good
def check_csv_file(df):
    needed_columns = ['date', 'amount', 'description']
    missing_columns = []
    for col in needed_columns:
        if col not in df.columns:
            missing_columns.append(col)
    
    if missing_columns:
        return False, f"Missing columns: {', '.join(missing_columns)}"
    return True, "Good file!"

# Function to call LLM and get category
def get_category_from_llm(client, description):
    try:
        prompt_text = llm_prompt.format(
            cat_list=', '.join(categories_list),
            desc=description
        )
        
        response = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[{"role": "user", "content": prompt_text}],
            temperature=0.1,
            max_tokens=50
        )
        
        result = json.loads(response.choices[0].message.content)
        category = result.get('category', 'Uncategorized')
        confidence = result.get('confidence', 0.5)
        
        return category, confidence
    
    except:
        return 'Uncategorized', 0.0

# Simple rule-based backup
def simple_category_rules(description):
    desc_lower = description.lower()
    
    if any(word in desc_lower for word in ['uber', 'ola', 'taxi', 'flight', 'hotel']):
        return 'Travel'
    if any(word in desc_lower for word in ['swiggy', 'zomato', 'restaurant', 'starbucks', 'coffee']):
        return 'Meals'
    if any(word in desc_lower for word in ['google', 'aws', 'microsoft', 'zoom', 'macbook']):
        return 'Equipment'
    if any(word in desc_lower for word in ['amazon', 'staples']):
        return 'Office Supplies'
    
    return 'Uncategorized'

# FIXED: Find problems in expenses (outlier detection works now)
def find_problems(df):
    df_with_problems = df.copy()
    df_with_problems['problem'] = 'OK'
    df_with_problems['problem_reason'] = ''
    
    # 1. Very high amounts (more than 3x average amount)
    avg_amount = df['amount'].mean()
    for index, row in df.iterrows():
        if row['amount'] > 3 * avg_amount:  # FIXED: Use overall average
            df_with_problems.at[index, 'problem'] = 'HIGH_AMOUNT'
            df_with_problems.at[index, 'problem_reason'] = f"Very high: ₹{row['amount']:.0f} (avg=₹{avg_amount:.0f})"
    
    # 2. Duplicate transactions (your Swiggy example)
    duplicate_mask = df.duplicated(subset=['description', 'amount'], keep=False)
    df_with_problems.loc[duplicate_mask, 'problem'] = 'DUPLICATE'
    df_with_problems.loc[duplicate_mask, 'problem_reason'] = 'Same transaction twice'
    
    # 3. Statistical outliers (Z-score method - catches ₹9999.99)
    z_scores = np.abs((df['amount'] - df['amount'].mean()) / df['amount'].std())
    outlier_mask = z_scores > 2  # More than 2 standard deviations
    for index in df[outlier_mask].index:
        if df_with_problems.at[index, 'problem'] == 'OK':  # Only if no other problem
            df_with_problems.at[index, 'problem'] = 'OUTLIER'
            df_with_problems.at[index, 'problem_reason'] = 'Unusual amount (statistical outlier)'
    
    return df_with_problems

# Main app
st.sidebar.title("Settings")

# API key setup
api_key = st.sidebar.text_input("Enter Groq API Key", type="password")
if st.sidebar.button("Test Connection"):
    try:
        client = Groq(api_key=api_key)
        client.chat.completions.create(model="llama-3.1-8b-instant", 
                                     messages=[{"role": "user", "content": "test"}],
                                     max_tokens=1)
        st.sidebar.success("✅ API Working!")
        st.session_state.client = client
    except:
        st.sidebar.error("❌ Bad API key")


# File upload
uploaded_file = st.file_uploader("Choose CSV file", type="csv")

if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file)
        is_good, message = check_csv_file(df)
        st.write(f"**File check:** {message}")
        
        if not is_good:
            st.stop()
        
        # Clean data
        df_clean = df.copy()
        df_clean['amount'] = pd.to_numeric(df_clean['amount'], errors='coerce')
        df_clean['date'] = pd.to_datetime(df_clean['date'], errors='coerce')
        df_clean['desc_clean'] = df_clean['description'].str.lower().str.strip()
        df_clean = df_clean.dropna(subset=['amount', 'date', 'desc_clean'])
        
        st.success(f"✅ Ready with {len(df_clean)} rows")
        st.session_state.clean_data = df_clean
        
        # Categorize button
        if st.button("🚀 Start Categorization", type="primary"):
            if 'client' in st.session_state:
                progress = st.progress(0)
                df_to_process = st.session_state.clean_data.copy()
                df_to_process['category'] = ''
                df_to_process['confidence'] = 0.0
                
                for i in range(len(df_to_process)):
                    row = df_to_process.iloc[i]
                    progress.progress((i+1)/len(df_to_process))
                    
                    category, conf = get_category_from_llm(st.session_state.client, row['desc_clean'])
                    if conf < 0.7:
                        category = simple_category_rules(row['desc_clean'])
                        conf = 0.8
                    
                    df_to_process.iloc[i, df_to_process.columns.get_loc('category')] = category
                    df_to_process.iloc[i, df_to_process.columns.get_loc('confidence')] = conf
                
                st.session_state.categorized_data = df_to_process
                st.success("✅ All expenses categorized!")
            else:
                st.error("Please test API connection first")
        
        # Show results
        if 'categorized_data' in st.session_state:
            final_df = st.session_state.categorized_data
            
            if st.button("🔍 Check for Problems"):
                final_df = find_problems(final_df)
                st.session_state.final_data = final_df
                st.success("✅ Checked for problems!")
            
            if 'final_data' in st.session_state:
                show_df = st.session_state.final_data
                total_amount = show_df['amount'].sum()
                
                # Summary
                col1, col2, col3 = st.columns(3)
                col1.metric("Total Spending", f"₹{total_amount:,.0f}")
                col2.metric("Rows", len(show_df))
                col3.metric("Avg Confidence", f"{show_df['confidence'].mean():.0%}")
                
                # Category table
                st.subheader("Spending by Category")
                cat_table = show_df.groupby('category')['amount'].agg(['count', 'sum']).round(0)
                cat_table['percent'] = (cat_table['sum']/total_amount*100).round(1)
                st.dataframe(cat_table.sort_values('sum', ascending=False))
                
                # Charts
                col1, col2 = st.columns(2)
                with col1:
                    st.subheader("📊 Bar Chart")
                    st.bar_chart(cat_table['sum'])
                
                with col2:
                    st.subheader("🥧 Pie Chart")
                    fig = px.pie(values=cat_table['sum'], names=cat_table.index, hole=0.4)
                    st.plotly_chart(fig, use_container_width=True)
                
                # Problems table - NOW WORKS!
                problems = show_df[show_df['problem'] != 'OK']
                if len(problems) > 0:
                    st.subheader("🚨 Problems Found")
                    st.error(f"Found {len(problems)} problems!")
                    st.dataframe(problems[['date', 'amount', 'description', 'category', 'problem', 'problem_reason']])
                else:
                    st.success("✅ No problems found!")
                
                # Download
                csv_data = show_df.to_csv(index=False).encode()
                st.download_button("⬇️ Download Report", csv_data, "report.csv", "text/csv")
    
    except Exception as e:
        st.error(f"Error: {str(e)}")

else:
    st.info("Please upload CSV file")
