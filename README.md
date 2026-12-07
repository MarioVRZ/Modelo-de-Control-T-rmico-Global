# Modelo-de-Control-T-rmico-Global
Este modelo trata de resolver un diseño preliminar de satélite tipo GNSS en órbita MEO. El entorno orbital es de dos casos extremos, uno frío y otro caliente para comprobar el funcionamiento de los sistemas más susceptibles a los cambios de temperatura, fundamentales para el posicionamiento. Este código genera entradas que utiliza el modelo local.

El código Global resuelve el entorno de cargas orbitales del satélite completo, generando gráficas que muestran la carga térmica recibida en distintas caras, superficies y sistemas internos de menor interés para la labor de posicionamiento.

De los datos obtenidos en el modelo Global, se introducen en el modelo Local, el cuál se basa en resolver los diferenciales térmicos y la estabilidad en la temperatura de los sistemas más delicados en varias órbitas y a lo largo de ellas.
Se tiene especial cuidado con el Reloj atómico de rubidio, ya que son los sistemas más sensibles a las variaciones de temperatura.

El código es preeliminar y generalista, utiliza un diseño de nodos de un satélite simplificado, sin embargo, permite incluir diseños más complejos, así como distintos tipos de sistemas, o relojes atómicos de otras características.

Requisitos:

pip install numpy

pip install scipy

python -m pip install -U pip
python -m pip install -U matplotlib
