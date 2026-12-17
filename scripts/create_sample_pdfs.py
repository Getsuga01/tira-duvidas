#!/usr/bin/env python
"""Create sample PDFs for testing the ingestion pipeline."""

from pathlib import Path

import fitz

output_dir = Path(__file__).parent.parent / "data" / "sources"
output_dir.mkdir(parents=True, exist_ok=True)

# Sample content for Lei 14.934/2024
lei_14934_content = """LEI Nº 14.934, DE 26 DE JULHO DE 2024

Institui o Imposto sobre Bens e Serviços (IBS) e a Contribuição Social sobre Operações com Bens e Serviços (CBS), e dá outras providências.

O PRESIDENTE DA REPÚBLICA Faço saber que o Congresso Nacional decreta e eu sanciono a seguinte Lei:

Art. 1º Fica instituído o Imposto sobre Bens e Serviços (IBS), de competência dos Estados, do Distrito Federal e dos Municípios, nos termos do art. 155-A da Constituição Federal.

Art. 2º Fica instituída a Contribuição Social sobre Operações com Bens e Serviços (CBS), de competência da União, nos termos do art. 195-A da Constituição Federal.

Art. 3º O IBS e a CBS incidem sobre:
I - operações com bens e serviços;
II - importação de bens e serviços;
III - exportação de bens e serviços, na forma da lei complementar.

Art. 4º A alíquota de referência do IBS será de 17,7% (dezessete vírgula sete por cento), conforme estabelece o art. 155-A, § 2º, da Constituição Federal.

Art. 5º A alíquota da CBS será de 8,8% (oito vírgula oito por cento), conforme estabelece o art. 195-A, § 1º, da Constituição Federal.

Art. 6º A base de cálculo do IBS e da CBS é o valor da operação, nos termos da lei complementar.

Seção I - Das Disposições Gerais

Art. 7º O IBS substitui o ICMS (imposto estadual) e o ISS (imposto municipal).

Art. 8º A CBS substitui o PIS/Pasep e a COFINS.

Art. 9º A transição para o novo sistema tributário ocorrerá de forma gradual, no período de 2029 a 2078, conforme cronograma estabelecido em lei complementar.

Art. 10. O Conselho Federativo do IBS (CFIBS) será o órgão responsável pela gestão do IBS.

Art. 11. Esta Lei entra em vigor na data de sua publicação, produzindo efeitos a partir de 1º de janeiro de 2029.

Brasília, 26 de julho de 2024; 203º da Independência e 136º da República.
"""

# Sample content for LC 214/2025
lc_214_content = """LEI COMPLEMENTAR Nº 214, DE 16 DE JANEIRO DE 2025

Regulamenta o Imposto sobre Bens e Serviços (IBS), a Contribuição Social sobre Operações com Bens e Serviços (CBS) e o Imposto Seletivo, e dá outras providências.

O PRESIDENTE DA REPÚBLICA Faço saber que o Congresso Nacional decreta e eu sanciono a seguinte Lei Complementar:

TÍTULO I - DISPOSIÇÕES GERAIS

Art. 1º Esta Lei Complementar regulamenta o IBS, a CBS e o Imposto Seletivo, nos termos dos arts. 155-A, 195-A e 153, § 7º, da Constituição Federal.

Art. 2º Para fins desta Lei Complementar, considera-se:
I - IBS: Imposto sobre Bens e Serviços, de competência dos Estados, do Distrito Federal e dos Municípios;
II - CBS: Contribuição Social sobre Operações com Bens e Serviços, de competência da União;
III - Imposto Seletivo: imposto federal sobre bens e serviços prejudiciais à saúde ou ao meio ambiente.

TÍTULO II - DO IBS E DA CBS

CAPÍTULO I - DA INCIDÊNCIA E DA BASE DE CÁLCULO

Art. 3º O IBS e a CBS incidem sobre:
I - operações com bens e serviços realizadas no território nacional;
II - importação de bens e serviços;
III - exportação de bens e serviços, com imunidade tributária.

Art. 4º A base de cálculo do IBS e da CBS é o valor da operação, incluídos os tributos incidentes, exceto o próprio IBS e a CBS.

Art. 5º A alíquota de referência do IBS é de 17,7% (dezessete vírgula sete por cento), a ser rateada entre Estados, Distrito Federal e Municípios.

Art. 6º A alíquota da CBS é de 8,8% (oito vírgula oito por cento).

CAPÍTULO II - DO CRÉDITO

Art. 7º O contribuinte poderá creditar-se do IBS e da CBS incidentes sobre bens e serviços adquiridos para uso na sua atividade econômica.

Art. 8º O crédito do IBS e da CBS será apurado mediante a aplicação das alíquotas respectivas sobre o valor dos bens e serviços adquiridos.

Art. 9º Não geram crédito as aquisições:
I - destinadas a consumo pessoal;
II - de bens e serviços não relacionados com a atividade econômica;
III - de operações isentas ou não tributadas.

CAPÍTULO III - DA TRANSIÇÃO

Art. 10. A transição do sistema atual para o IBS e a CBS ocorrerá em duas fases:
I - Fase 1 (2029-2032): teste e calibração, com alíquotas reduzidas;
II - Fase 2 (2033-2078): transição gradual, com redução progressiva do ICMS, ISS, PIS/Pasep e COFINS.

Art. 11. Durante a transição, o IBS e a CBS conviverão com os tributos atuais.

TÍTULO III - DO IMPOSTO SELETIVO

Art. 12. O Imposto Seletivo incide sobre:
I - cigarros e derivados do tabaco;
II - bebidas alcoólicas;
III - bebidas açucaradas;
IV - veículos automotores;
V - embarcações e aeronaves de uso recreativo;
VI - bens e serviços prejudiciais ao meio ambiente.

Art. 13. As alíquotas do Imposto Seletivo serão fixadas em ato do Poder Executivo.

TÍTULO IV - DISPOSIÇÕES FINAIS

Art. 14. O CFIBS editará atos normativos para regulamentar a operacionalização do IBS.

Art. 15. Esta Lei Complementar entra em vigor na data de sua publicação.

Brasília, 16 de janeiro de 2025; 204º da Independência e 137º da República.
"""

# Sample content for Ato Conjunto 7/2026
ato_conjunto_content = """ATO CONJUNTO RFB/CGIBS Nº 7, DE 15 DE MARÇO DE 2026

Estabelece procedimentos para a emissão de Nota Fiscal Eletrônica (NF-e) e Nota Fiscal de Consumidor Eletrônica (NFC-e) no âmbito do IBS e da CBS.

O SECRETÁRIO ESPECIAL DA RECEITA FEDERAL DO BRASIL E O PRESIDENTE DO CONSELHO FEDERATIVO DO IBS, no uso das atribuições que lhes conferem o art. 155-A, § 4º, e o art. 195-A, § 3º, da Constituição Federal, resolvem:

Art. 1º A emissão de NF-e e NFC-e deverá conter, obrigatoriamente, os seguintes campos referentes ao IBS e à CBS:
I - alíquota do IBS aplicada;
II - alíquota da CBS aplicada;
III - valor do IBS destacado;
IV - valor da CBS destacado;
V - código de regime tributário (Simples Nacional, regime normal, etc.).

Art. 2º Para operações no Simples Nacional, a NF-e deverá indicar:
I - a alíquota efetiva do Simples Nacional;
II - a parcela correspondente ao IBS;
III - a parcela correspondente à CBS.

Art. 3º A partir de 1º de janeiro de 2029, todos os emitentes de NF-e e NFC-e deverão adaptar seus sistemas para incluir os campos de que trata o art. 1º.

Art. 4º O CFIBS e a RFB disponibilizarão ambiente de homologação para testes a partir de 1º de julho de 2028.

Art. 5º Este Ato Conjunto entra em vigor na data de sua publicação.

Brasília, 15 de março de 2026.
"""

# Sample content for NT 2025.002 v1.60
nt_2025_content = """NOTA TÉCNICA 2025.002 v1.60

Especificação Técnica da NF-e/NFC-e para o Novo Modelo Tributário (IBS/CBS)

VERSÃO 1.60 - MARÇO 2026

1. INTRODUÇÃO

Esta Nota Técnica estabelece as alterações no leiaute da NF-e e NFC-e para acomodar o novo modelo tributário baseado no IBS (Imposto sobre Bens e Serviços) e CBS (Contribuição Social sobre Operações com Bens e Serviços), conforme Lei Complementar nº 214/2025.

2. ALTERAÇÕES NO LEIAUTE

2.1 Grupo de Tributação do IBS (Novo)
- Campo: vIBS (Valor do IBS) - Tipo: Numeric (13,2) - Obrigatório
- Campo: pIBS (Alíquota do IBS) - Tipo: Numeric (5,2) - Obrigatório
- Campo: cRegTribIBS (Código de Regime Tributário do IBS) - Tipo: Numeric (2) - Obrigatório

2.2 Grupo de Tributação da CBS (Novo)
- Campo: vCBS (Valor da CBS) - Tipo: Numeric (13,2) - Obrigatório
- Campo: pCBS (Alíquota da CBS) - Tipo: Numeric (5,2) - Obrigatório
- Campo: cRegTribCBS (Código de Regime Tributário da CBS) - Tipo: Numeric (2) - Obrigatório

2.3 Grupo do Imposto Seletivo (Novo)
- Campo: vIS (Valor do Imposto Seletivo) - Tipo: Numeric (13,2) - Condicional
- Campo: pIS (Alíquota do Imposto Seletivo) - Tipo: Numeric (5,2) - Condicional

2.4 Alterações no Grupo de ICMS
- Campo: vICMS - Mantido para período de transição (2029-2078)
- Campo: pICMS - Mantido para período de transição
- Novo campo: cTransicaoICMS (Código de Transição ICMS) - Tipo: Numeric (1)

2.5 Alterações no Grupo de ISS
- Campo: vISS - Mantido para período de transição (2029-2078)
- Novo campo: cTransicaoISS (Código de Transição ISS) - Tipo: Numeric (1)

3. CÓDIGOS DE REGIME TRIBUTÁRIO (cRegTribIBS / cRegTribCBS)

| Código | Descrição |
|--------|-----------|
| 00 | Regime Normal - Apuração por Débito/Crédito |
| 01 | Simples Nacional - Anexo I |
| 02 | Simples Nacional - Anexo II |
| 03 | Simples Nacional - Anexo III |
| 04 | Simples Nacional - Anexo IV |
| 05 | Simples Nacional - Anexo V |
| 06 | Microempreendedor Individual (MEI) |
| 07 | Regime Especial - Exportação |
| 08 | Regime Especial - ZFM (Zona Franca de Manaus) |
| 09 | Regime Especial - Outros |

4. REGRAS DE VALIDAÇÃO

4.1 Regra: O valor do IBS (vIBS) deve ser igual à base de cálculo multiplicada pela alíquota (pIBS / 100).
4.2 Regra: O valor da CBS (vCBS) deve ser igual à base de cálculo multiplicada pela alíquota (pCBS / 100).
4.3 Regra: Para operações no Simples Nacional, a soma de pIBS + pCBS deve ser igual à alíquota efetiva do Simples Nacional.
4.4 Regra: O campo cRegTribIBS é obrigatório quando houver incidência de IBS.
4.5 Regra: O campo cRegTribCBS é obrigatório quando houver incidência de CBS.

5. CRONOGRAMA DE IMPLANTAÇÃO

| Fase | Período | Descrição |
|------|---------|-----------|
| Homologação | Jul/2028 - Dez/2028 | Ambiente de testes disponível |
| Produção - Fase 1 | Jan/2029 - Dez/2032 | Alíquotas de teste (IBS: 0,1%, CBS: 0,05%) |
| Produção - Fase 2 | Jan/2033 - Dez/2078 | Transição gradual |

6. EXEMPLOS

6.1 Exemplo: Operação normal (Regime Normal)
- Base de cálculo: R$ 1.000,00
- pIBS: 17,70
- pCBS: 8,80
- vIBS: R$ 177,00
- vCBS: R$ 88,00
- cRegTribIBS: 00
- cRegTribCBS: 00

6.2 Exemplo: Simples Nacional (Anexo I - Alíquota efetiva 4,0%)
- Base de cálculo: R$ 1.000,00
- pIBS: 2,50
- pCBS: 1,50
- vIBS: R$ 25,00
- vCBS: R$ 15,00
- cRegTribIBS: 01
- cRegTribCBS: 01

7. REFERÊNCIAS
- Lei Complementar nº 214/2025
- Lei nº 14.934/2024
- Ato Conjunto RFB/CGIBS nº 7/2026
- Constituição Federal (arts. 155-A, 195-A, 153 § 7º)
"""

def create_pdf(content, filename, title):
    """Create a PDF with the given content."""
    doc = fitz.open()

    # Add title page
    page = doc.new_page()
    page.insert_text((50, 50), title, fontsize=16)
    page.insert_text((50, 80), "=" * 50, fontsize=12)

    # Add content pages
    y = 120
    for line in content.split('\n'):
        if y > 780:
            page = doc.new_page()
            y = 50
        page.insert_text((50, y), line, fontsize=10)
        y += 14

    filepath = output_dir / filename
    doc.save(str(filepath))
    doc.close()
    print(f"Created: {filepath}")

if __name__ == "__main__":
    create_pdf(lei_14934_content, "lei_14934_2024.pdf", "LEI Nº 14.934/2024")
    create_pdf(lc_214_content, "lc_214_2025.pdf", "LEI COMPLEMENTAR Nº 214/2025")
    create_pdf(ato_conjunto_content, "ato_conjunto_7_2026.pdf", "ATO CONJUNTO RFB/CGIBS Nº 7/2026")
    create_pdf(nt_2025_content, "nt_2025_002_v160.pdf", "NOTA TÉCNICA 2025.002 v1.60")
    print("\nAll sample PDFs created successfully!")
