from setuptools import setup, find_packages

setup(
    name='TradingEnv',
    version='0.1',
    description='Trading environment for RL',
    packages=find_packages(),
    install_requires=[
        'numpy',
        'pandas',
        # 'gymnasium',
        'gym==0.26.2',
        'bokeh',
    ],
    package_data={
        '': ['autoscale_cb.js']
    },
    include_package_data=True

)