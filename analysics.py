import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.family'] = ['Arial Unicode MS', 'DejaVu Sans', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False

def load_data():
    df = pd.read_csv('QC_IT - Sheet.csv')
    df.columns = df.columns.str.strip()
    return df

def process_salary(salary_str):
    if pd.isna(salary_str) or salary_str == 'Thương lượng' or salary_str == 'Thượng lượng':
        return None, None, 'Thương lượng'
    
    salary_str = str(salary_str).replace(',', '').replace(' ', '')
    
    if 'USD' in salary_str:
        exchange_rate = 24000

        numbers = re.findall(r'\d+', salary_str)
        if len(numbers) >= 2:
            min_usd = int(numbers[0])
            max_usd = int(numbers[1])
            return min_usd * exchange_rate, max_usd * exchange_rate, 'USD'
        elif len(numbers) == 1:
            usd_amount = int(numbers[0])
            return usd_amount * exchange_rate, usd_amount * exchange_rate, 'USD'

    elif 'triệu' in salary_str:
        numbers = re.findall(r'\d+', salary_str)
        if len(numbers) >= 2:
            min_salary = int(numbers[0]) * 1000000
            max_salary = int(numbers[1]) * 1000000
            return min_salary, max_salary, 'VND'
        elif len(numbers) == 1:
            salary = int(numbers[0]) * 1000000
            return salary, salary, 'VND'
 
    elif 'vnd' in salary_str.lower():
        numbers = re.findall(r'\d+', salary_str)
        if numbers:
            salary = int(numbers[0])
            return salary, salary, 'VND'
    
    return None, None, 'Thương lượng'

def standardize_level(level):
    if pd.isna(level):
        return 'Unknown'
    
    level = str(level).strip().lower()
    
    if 'fresher' in level or 'fresh' in level:
        return 'Fresher'
    elif 'junior' in level:
        return 'Junior'
    elif 'mid' in level or 'middle' in level:
        return 'Mid'
    elif 'senior' in level:
        return 'Senior'
    elif 'staff' in level:
        return 'Staff'
    elif 'manager' in level or 'lead' in level:
        return 'Manager/Lead'
    else:
        return 'Other'

def analyze_qc_jobs():

    df = load_data()
    print(f"Tổng số việc làm QC: {len(df)}")
    print(f"Các cột trong dữ liệu: {list(df.columns)}")
    
    salary_data = df['Mức lương'].apply(process_salary)
    df['Min_Salary'] = [x[0] for x in salary_data]
    df['Max_Salary'] = [x[1] for x in salary_data]
    df['Salary_Type'] = [x[2] for x in salary_data]
    df['Avg_Salary'] = (df['Min_Salary'] + df['Max_Salary']) / 2
    
    df['Level_Standardized'] = df['Level'].apply(standardize_level)
    
    fig, axes = plt.subplots(2, 3, figsize=(20, 12))
    fig.suptitle('Phân tích Nhu cầu Việc làm QC tại Việt Nam', fontsize=16, fontweight='bold')
    
    level_counts = df['Level_Standardized'].value_counts()
    axes[0, 0].pie(level_counts.values, labels=level_counts.index, autopct='%1.1f%%')
    axes[0, 0].set_title('Phân bố theo Level')

    job_type_counts = df['Loại công việc'].value_counts()
    axes[0, 1].bar(range(len(job_type_counts)), job_type_counts.values)
    axes[0, 1].set_xticks(range(len(job_type_counts)))
    axes[0, 1].set_xticklabels(job_type_counts.index, rotation=45, ha='right')
    axes[0, 1].set_title('Phân bố theo Loại công việc')
    axes[0, 1].set_ylabel('Số lượng việc làm')

    salary_df = df[df['Avg_Salary'].notna()].copy()
    if not salary_df.empty:
        salary_by_level = salary_df.groupby('Level_Standardized')['Avg_Salary'].mean() / 1000000
        axes[0, 2].bar(salary_by_level.index, salary_by_level.values)
        axes[0, 2].set_title('Mức lương trung bình theo Level (triệu VND)')
        axes[0, 2].set_ylabel('Mức lương (triệu VND)')
        axes[0, 2].tick_params(axis='x', rotation=45)

    company_counts = df['Công ty'].value_counts().head(10)
    axes[1, 0].barh(range(len(company_counts)), company_counts.values)
    axes[1, 0].set_yticks(range(len(company_counts)))
    axes[1, 0].set_yticklabels(company_counts.index)
    axes[1, 0].set_title('Top 10 Công ty tuyển dụng QC nhiều nhất')
    axes[1, 0].set_xlabel('Số lượng việc làm')

    location_counts = df['Địa điểm'].value_counts().head(8)
    axes[1, 1].pie(location_counts.values, labels=location_counts.index, autopct='%1.1f%%')
    axes[1, 1].set_title('Phân bố theo Địa điểm (Top 8)')

    level_jobtype = pd.crosstab(df['Level_Standardized'], df['Loại công việc'])
    sns.heatmap(level_jobtype, annot=True, fmt='d', cmap='Blues', ax=axes[1, 2])
    axes[1, 2].set_title('Ma trận Level vs Loại công việc')
    axes[1, 2].set_xlabel('Loại công việc')
    axes[1, 2].set_ylabel('Level')
    
    plt.tight_layout()
    plt.show()
    
    return df, salary_df

def detailed_salary_analysis(df, salary_df):
    
    print("\n" + "="*60)
    print("PHÂN TÍCH CHI TIẾT MỨC LƯƠNG")
    print("="*60)

    print(f"\nSố lượng việc làm có thông tin lương cụ thể: {len(salary_df)}/{len(df)} ({len(salary_df)/len(df)*100:.1f}%)")
    print(f"Số lượng việc làm thương lượng: {len(df[df['Salary_Type'] == 'Thương lượng'])}")
    
    if not salary_df.empty:
        print(f"\nMức lương trung bình: {salary_df['Avg_Salary'].mean()/1000000:.1f} triệu VND")
        print(f"Mức lương trung vị: {salary_df['Avg_Salary'].median()/1000000:.1f} triệu VND")
        print(f"Mức lương thấp nhất: {salary_df['Min_Salary'].min()/1000000:.1f} triệu VND")
        print(f"Mức lương cao nhất: {salary_df['Max_Salary'].max()/1000000:.1f} triệu VND")

        print("\n--- Mức lương trung bình theo Level ---")
        level_salary = salary_df.groupby('Level_Standardized')['Avg_Salary'].agg(['mean', 'count'])
        level_salary['mean'] = level_salary['mean'] / 1000000
        level_salary.columns = ['Lương TB (triệu)', 'Số lượng']
        print(level_salary.round(1))

        print("\n--- Mức lương trung bình theo Loại công việc ---")
        jobtype_salary = salary_df.groupby('Loại công việc')['Avg_Salary'].agg(['mean', 'count'])
        jobtype_salary['mean'] = jobtype_salary['mean'] / 1000000
        jobtype_salary.columns = ['Lương TB (triệu)', 'Số lượng']
        print(jobtype_salary.round(1))

def analyze_skills(df):
    
    print("\n" + "="*60)
    print("PHÂN TÍCH KỸ NĂNG YÊU CẦU")
    print("="*60)

    all_requirements = (df['Mô tả'].fillna('') + ' ' + df['Yêu cầu'].fillna('')).str.lower()

    skills_keywords = [
        'selenium', 'api testing', 'automation', 'jira', 'testng', 'postman',
        'sql', 'javascript', 'python', 'java', 'cypress', 'junit', 'agile',
        'scrum', 'jenkins', 'git', 'performance testing', 'load testing',
        'mobile testing', 'security testing', 'ci/cd', 'jmeter', 'maven',
        'gradle', 'rest api', 'soap', 'mysql', 'mongodb', 'docker', 'kubernetes'
    ]
    
    skill_counts = {}
    for skill in skills_keywords:
        count = all_requirements.str.contains(skill, na=False).sum()
        if count > 0:
            skill_counts[skill] = count

    sorted_skills = sorted(skill_counts.items(), key=lambda x: x[1], reverse=True)
    
    print("Top 15 kỹ năng/công nghệ được yêu cầu nhiều nhất:")
    for i, (skill, count) in enumerate(sorted_skills[:15], 1):
        percentage = (count / len(df)) * 100
        print(f"{i:2d}. {skill.upper():<20}: {count:3d} jobs ({percentage:4.1f}%)")

    if sorted_skills:
        top_skills = dict(sorted_skills[:12])
        
        plt.figure(figsize=(12, 8))
        plt.barh(range(len(top_skills)), list(top_skills.values()))
        plt.yticks(range(len(top_skills)), [skill.upper() for skill in top_skills.keys()])
        plt.xlabel('Số lượng việc làm yêu cầu')
        plt.title('Top 12 Kỹ năng/Công nghệ được yêu cầu nhiều nhất trong QC')
        plt.gca().invert_yaxis()

        for i, v in enumerate(top_skills.values()):
            plt.text(v + 0.1, i, str(v), va='center')
            
        plt.tight_layout()
        plt.show()

def print_insights(df, salary_df):
    
    print("\n" + "="*60)
    print("TỔNG KẾT VÀ INSIGHTS")
    print("="*60)
    
    total_jobs = len(df)
    automation_jobs = len(df[df['Loại công việc'].str.contains('Automation', na=False)])
    manual_jobs = len(df[df['Loại công việc'].str.contains('Manual', na=False)])
    
    print(f"📊 Tổng quan thị trường:")
    print(f"   • Tổng số việc làm QC: {total_jobs}")
    print(f"   • Automation Testing: {automation_jobs} jobs ({automation_jobs/total_jobs*100:.1f}%)")
    print(f"   • Manual Testing: {manual_jobs} jobs ({manual_jobs/total_jobs*100:.1f}%)")

    top_level = df['Level_Standardized'].mode()[0]
    top_level_count = df['Level_Standardized'].value_counts().iloc[0]
    print(f"   • Level phổ biến nhất: {top_level} ({top_level_count} jobs)")

    top_location = df['Địa điểm'].mode()[0]
    top_location_count = df['Địa điểm'].value_counts().iloc[0]
    print(f"   • Địa điểm có nhiều cơ hội nhất: {top_location} ({top_location_count} jobs)")
    
    if not salary_df.empty:
        avg_salary = salary_df['Avg_Salary'].mean() / 1000000
        print(f"   • Mức lương trung bình: {avg_salary:.1f} triệu VND")

        level_salary = salary_df.groupby('Level_Standardized')['Avg_Salary'].mean()
        highest_paid_level = level_salary.idxmax()
        highest_salary = level_salary.max() / 1000000
        print(f"   • Level có lương cao nhất: {highest_paid_level} ({highest_salary:.1f} triệu VND)")
    
    print(f"\n💡 Khuyến nghị:")
    print(f"   • Automation Testing đang có nhu cầu cao ({automation_jobs/total_jobs*100:.1f}% tổng số jobs)")
    print(f"   • Nên tập trung học các kỹ năng: Selenium, API Testing, JIRA, SQL")
    print(f"   • {top_location} là thị trường có nhiều cơ hội nhất")
    print(f"   • Level {top_level} có nhiều cơ hội việc làm nhất")

def main():
    print("PHÂN TÍCH NHU CẦU VIỆC LÀM QC TẠI VIỆT NAM")
    print("="*60)
    
    try:
        df, salary_df = analyze_qc_jobs()
        detailed_salary_analysis(df, salary_df)
        analyze_skills(df)
        print_insights(df, salary_df)
        
        print(f"\n✅ Phân tích hoàn tất! Đã xử lý {len(df)} việc làm QC.")
        
    except FileNotFoundError:
        print("❌ Không tìm thấy file 'QC_IT - Sheet.csv'. Vui lòng kiểm tra đường dẫn file.")
    except Exception as e:
        print(f"❌ Có lỗi xảy ra: {str(e)}")

if __name__ == "__main__":
    main()