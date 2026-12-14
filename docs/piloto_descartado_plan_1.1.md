# Descartado: plan 1.1 y piloto con la inicialización de timm (13/12/2026)

Plan 1.1 registrado y piloto (partición 1, semilla 42) de las tres redes, con la capa final inicializada por timm.
MobileNetV4 quedó con QWK de prueba 0.8376 porque timm inicializa su capa final con U(±1/√5) (pérdida inicial 5.47).
Se cambió a la inicialización por defecto de PyTorch en las tres redes (plan 1.2, ver el anexo de
`plan_experimentos_v3 v1.2.md`). Se conserva solo como registro; no se usa en el análisis.
