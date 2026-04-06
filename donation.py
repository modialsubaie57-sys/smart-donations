#نظام ذكي لتوجيه التبرعات حسب الاحتياج الفعلي، مع مراعاة العدالة بين المناطق
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LinearRegression
from sklearn.metrics import classification_report

# قراءة وتنظيف البيانات
df = pd.read_csv('QuarterlyDonationCollection forEhsan Platform2025.csv', encoding='utf-8')
df.columns = df.columns.str.strip()
df['وصف المؤشر'] = df['وصف المؤشر'].str.strip()
df['القيمة'] = df['القيمة'].astype(str).str.replace(r'[^\d.]', '', regex=True)
df['القيمة'] = pd.to_numeric(df['القيمة'], errors='coerce')
df.dropna(subset=['القيمة'], inplace=True)

# استخراج المؤشرات
donations = df[df['وصف المؤشر'].str.contains('تبرعات')]
operations = df[df['وصف المؤشر'].str.contains('العمليات')]
associations = df[df['وصف المؤشر'].str.contains('الجمعيات')]

# تجميع المتوسطات حسب الربع
donations_avg = donations.groupby('الربع')['القيمة'].mean().reset_index(name='donation_avg')
operations_avg = operations.groupby('الربع')['القيمة'].mean().reset_index(name='operation_avg')
associations_avg = associations.groupby('الربع')['القيمة'].mean().reset_index(name='association_avg')

# دمج المؤشرات
merged = donations_avg.merge(operations_avg, on='الربع').merge(associations_avg, on='الربع')

# إضافة صفين تقديريين للربع الثالث والرابع
extra_rows = pd.DataFrame({
    'الربع': ['الثالث', 'الرابع'],
    'donation_avg': [1600000, 1900000],
    'operation_avg': [125000, 145000],
    'association_avg': [850, 950]
})
merged = pd.concat([merged, extra_rows], ignore_index=True)

# تحويل أسماء الأرباع إلى الإنجليزية
quarter_map = {'الأول': 'Q1', 'الثاني': 'Q2', 'الثالث': 'Q3', 'الرابع': 'Q4'}
merged['Quarter'] = merged['الربع'].map(quarter_map)

# إضافة عمود وهمي للمناطق
regions = ['Riyadh', 'Makkah', 'Eastern', 'Madinah']
merged['Region'] = regions * (len(merged) // len(regions)) + regions[:len(merged) % len(regions)]

# حساب مؤشرات الكفاءة والفجوة والعدالة
merged['Donation per Operation'] = merged['donation_avg'] / merged['operation_avg']
merged['Donation per Association'] = merged['donation_avg'] / merged['association_avg']
merged['Support Balance Index'] = merged['donation_avg'] / (merged['operation_avg'] + merged['association_avg'])
merged['Justice Index'] = merged['donation_avg'] / (merged['operation_avg'] * merged['association_avg'])

# تصنيف مستوى الفجوة
q1, q2 = merged['Donation per Operation'].quantile([0.33, 0.66])
def classify_gap(value):
    if value <= q1:
        return 'High Gap'
    elif value <= q2:
        return 'Medium Gap'
    else:
        return 'Low Gap'
merged['Gap Level'] = merged['Donation per Operation'].apply(classify_gap)

# 📊 Pie Chart: توزيع الفجوات حسب المناطق
gap_counts = merged.groupby('Region')['Gap Level'].value_counts().unstack().fillna(0)
plt.figure(figsize=(6,6))
plt.pie(gap_counts.sum(), labels=gap_counts.sum().index, autopct='%1.1f%%', startangle=90, colors=sns.color_palette('pastel'))
plt.title('Gap Level Distribution Across Regions')
plt.tight_layout()
plt.savefig('gap_level_pie_chart.png')
plt.show()

# 📊 Bar Chart: مؤشر العدالة لكل منطقة
plt.figure(figsize=(6,4))
sns.barplot(data=merged, x='Region', y='Justice Index', hue='Region', palette='Blues', legend=False)
plt.title('Justice Index by Region')
plt.xlabel('Region')
plt.ylabel('Justice Index')
plt.tight_layout()
plt.savefig('justice_index_bar_chart.png')
plt.show()

# 📈 نموذج تنبؤي للفجوة القادمة
X_pred = merged[['donation_avg', 'operation_avg', 'association_avg']]
y_pred = merged['Donation per Operation']
reg_model = LinearRegression()
reg_model.fit(X_pred, y_pred)
future_gap = reg_model.predict(X_pred)
merged['Predicted Gap'] = future_gap

# 📈 Line Plot: الفجوة المتوقعة عبر الأرباع
plt.figure(figsize=(6,4))
sns.lineplot(data=merged, x='Quarter', y='Predicted Gap', hue='Region', marker='o')
plt.title('Predicted Gap Trend Over Quarters')
plt.xlabel('Quarter')
plt.ylabel('Predicted Gap')
plt.tight_layout()
plt.savefig('predicted_gap_lineplot.png')
plt.show()

# 🧠 النموذج التصنيفي
X = merged[['donation_avg', 'operation_avg', 'association_avg']]
y = merged['Gap Level']
clf_model = DecisionTreeClassifier(max_depth=3)
clf_model.fit(X, y)
y_class = clf_model.predict(X)

# شاشة تنفيذ بالعربية
print("\n🤖 النموذج التصنيفي لتحديد الفجوة:")
print("- نوع النموذج: Decision Tree Classifier")
print("- الهدف: توقع مستوى الفجوة بناءً على المؤشرات")
print("\n📊 تقرير التصنيف:")
print(classification_report(y, y_class))

print("\n🔍 توصيات موجهة للحملات حسب الربع والمنطقة:")
for idx, row in merged.iterrows():
    print(f"- الربع {row['الربع']} | المنطقة: {row['Region']}")
    print(f"  • مستوى الفجوة الحالي: {row['Gap Level']}")
    print(f"  • الفجوة المتوقعة: {row['Predicted Gap']:.2f}")
    print(f"  • مؤشر العدالة: {row['Justice Index']:.6f}")
    if row['Justice Index'] < merged['Justice Index'].mean():
        print("  → توزيع الدعم غير عادل نسبيًا. يُنصح بإعادة توجيه الحملات لهذه المنطقة.\n")
    elif row['Gap Level'] == 'High Gap':
        print("  → يُنصح بتكثيف الحملات لتحقيق عدالة توزيع الدعم.\n")
    else:
        print("  → الأداء جيد. يُنصح بالحفاظ على الاستراتيجية الحالية.\n")

print("\n📡 توصية استراتيجية:")
print("يمكن ربط هذا النظام بمنصة إحسان لتوجيه الحملات بناءً على الفجوة الفعلية، وبسدايا لتحليل البيانات الوطنية وتعزيز العدالة التوزيعية.")
