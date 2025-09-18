{
    'name': 'Manufacturing Reports',
    'version': '1.0',
    'category': 'Manufacturing',
    'summary': 'Ürün Ağacı (BOM) raporu',
    'depends': ['mrp', 'web'],
    'data': [
        'security/ir.model.access.csv',        
        'views/menus.xml',
        'views/maintenance_ai_view.xml',
    ],
    'installable': True,
    'application': False,
}
