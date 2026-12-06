# 固定Jupyter基础镜像，只加入代码与Notebook，不把模型/数据打进镜像。
FROM jupyter/base-notebook@sha256:6bf7e6e661508753977143021abddfbe3bd36229641543c9b029cd00dd4e7e0c
# root只用于构建时设置目录权限，实际Jupyter以UID1000运行。
USER root
COPY --chown=1000:100 project /opt/bsr/project
COPY --chown=1000:100 notebooks /opt/bsr/notebooks
COPY --chown=1000:100 container /opt/bsr/container
RUN mkdir -p /home/jovyan/work/bsr && chown -R 1000:100 /home/jovyan/work/bsr /opt/bsr
# BSR_WORKSPACE指向持久化卷；退出容器后数据、环境和结果仍保留。
ENV BSR_PROJECT=/opt/bsr/project BSR_WORKSPACE=/home/jovyan/work/bsr CONDA_ENVS_PATH=/home/jovyan/work/bsr/envs NVIDIA_VISIBLE_DEVICES=all NVIDIA_DRIVER_CAPABILITIES=compute,utility PYTHONDONTWRITEBYTECODE=1
USER 1000
WORKDIR /opt/bsr
# 所有子命令先经过entrypoint，准备链接和环境变量后再分派。
ENTRYPOINT ["tini", "-g", "--", "/bin/bash", "/opt/bsr/container/entrypoint.sh"]
CMD ["lab"]
