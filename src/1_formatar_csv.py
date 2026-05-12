import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill, Alignment

df = pd.read_csv('MINA-BR_Rotulada.csv', encoding='utf-8')

output = 'MINA-BR_Rotulada_Editada.xlsx'
df.to_excel(output, index=False)

# Formatar cabeçalho e largura das colunas
wb = load_workbook(output)
ws = wb.active

# Cabeçalho em negrito com fundo bege
header_fill = PatternFill('solid', start_color='FAE6F9')
for cell in ws[1]:
    cell.font = Font(bold=True, name='Arial')
    cell.fill = header_fill
    cell.alignment = Alignment(horizontal='center')

# Ajustar largura das colunas
for col in ws.columns:
    max_len = max(len(str(cell.value)) if cell.value else 0 for cell in col)
    ws.column_dimensions[col[0].column_letter].width = min(max_len + 2, 50)

wb.save(output)
print('Arquivo salvo com sucesso!')