# 发布与下载

源码进入普通Git仓库；大镜像进入GHCR或Release附件，不提交到Git历史。原有中文详注镜像归档为285,324,090字节，超过Git普通单文件100MiB限制。

## 自动发布

1. 推送完整源码到main后查看Actions中的“Verify and publish BSR container”。
2. 流程检查发布内容、构建Linux amd64镜像、在容器内执行静态verify，成功后发布 `ghcr.io/yeren101/bsr_reproduction:latest` 和 `sha-提交前12位`。
3. 包首次发布后，检查Packages页面的可见性。源码公开不保证包自动公开。
4. 普通GitHub托管CPU runner不具备本实验所需GPU，不在CI中运行正式攻击。

## 生成带离线镜像的Release

在已配置Git认证且源码已推送的终端执行：

```bash
git tag v2026.12.06
git push origin v2026.12.06
```

版本号仅为示例，若已存在应使用新的版本，不能覆盖原tag。对应Actions会发布该版本镜像，并通过 `docker save` 生成可加载的 `.docker.tar.gz` 和SHA256附件。它是该提交重新构建的镜像，与早先本地归档的image ID不保证相同。

下载附件后在Bash中核对并导入（将文件名替换为实际版本）：

```bash
sha256sum -c bsr-notebook-v2026.12.06-linux-amd64.docker.tar.gz.sha256
docker load -i bsr-notebook-v2026.12.06-linux-amd64.docker.tar.gz
docker run --rm bsr-notebook:v2026.12.06 verify
```

也可以在Release网页上传现有中文详注版归档及其.sha256，保留原tag `bsr-notebook:2026-12-06-commented`。仓库中不包含该大归档，原文件仍留在本地交付目录。

## 发布凭据

工作流使用GitHub内置的 `GITHUB_TOKEN`，无需在代码中写个人token。若工作流因组织/仓库策略缺少packages写权限而失败，应依据Actions错误检查工作流权限，不能把失败写成已发布。

## 官方依据

- [GitHub普通仓库大文件限制](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github)
- [用Actions发布Docker镜像](https://docs.github.com/en/actions/tutorials/publish-packages/publish-docker-images)
- [GHCR认证、包与仓库关联](https://docs.github.com/en/packages/working-with-a-github-packages-registry/working-with-the-container-registry)
