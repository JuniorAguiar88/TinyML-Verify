# confirmar_25_registros_virgens.py
# Lista oficial dos 48 registros do MIT-BIH Arrhythmia Database (PhysioNet mitdb)
TODOS = [
    '100','101','102','103','104','105','106','107','108','109',
    '111','112','113','114','115','116','117','118','119',
    '121','122','123','124',
    '200','201','202','203','205','207','208','209','210',
    '212','213','214','215','217','219',
    '220','221','222','223','228',
    '230','231','232','233','234',
]
USADOS = [
    '108','109','111','112','113','114','115','116','117','121',
    '122','123','124','220','221','222','223','228','230','231',
    '232','233','234',
]
virgens = sorted(set(TODOS) - set(USADOS))
print('total oficial :', len(TODOS))
print('usados        :', len(USADOS))
print('virgens       :', len(virgens))
print(virgens)
assert len(TODOS) == 48 and len(USADOS) == 23 and len(virgens) == 25, 'contagem nao fecha'
print('OK')