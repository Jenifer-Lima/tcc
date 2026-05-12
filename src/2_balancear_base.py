import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill, Alignment

def formatar_aba(ws):
    header_fill = PatternFill('solid', start_color='FAE6F9')
    for cell in ws[1]:
        cell.font = Font(bold=True, name='Arial')
        cell.fill = header_fill
        cell.alignment = Alignment(horizontal='center')
    for col in ws.columns:
        max_len = max(len(str(cell.value)) if cell.value else 0 for cell in col)
        ws.column_dimensions[col[0].column_letter].width = min(max_len + 2, 50)


df = pd.read_excel('MINA-BR_Rotulada_Editada.xlsx')

odio = df[df['odio'] == 1]

#Separar comentários com certeza não misóginos
colunas_discurso_odio = ['disc_clas_1', 'disc_clas_2', 'disc_clas_3']
nao_odio = df[df['odio'] == 0]
soma_votos = nao_odio[colunas_discurso_odio].sum(axis=1)
nao_odio_filtrado = nao_odio[soma_votos == 0]

print(f'Não ódio original: {len(nao_odio)}')
print(f'Não ódio filtrado: {len(nao_odio_filtrado)}')
print(f'Ódio: {len(odio)}')

#balancear
nao_odio_balanceado = nao_odio_filtrado.sample(n=len(odio), random_state=42)
balanceado = pd.concat([odio, nao_odio_balanceado])
balanceado = balanceado.sample(frac=1, random_state=42).reset_index(drop=True)

#salvar arquivos
output = 'MINA-BR_Rotulada_Editada.xlsx'
wb = load_workbook(output)
for aba in ['Odio', 'Nao odio', 'Nao odio filtrado', 'Base_balanceada']:
    if aba in wb.sheetnames:
        del wb[aba]
wb.save(output)

with pd.ExcelWriter(output, engine='openpyxl', mode='a', if_sheet_exists='replace') as writer:
    odio.to_excel(writer, sheet_name='Odio', index=False)
    nao_odio.to_excel(writer, sheet_name='Nao odio', index=False)
    nao_odio_filtrado.to_excel(writer, sheet_name='Nao odio filtrado', index=False)
    balanceado.to_excel(writer, sheet_name='Base_balanceada', index=False)

wb = load_workbook(output)
for ws in wb.worksheets:
    formatar_aba(ws)

wb.save(output)