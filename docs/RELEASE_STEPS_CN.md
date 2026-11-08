# GitHub 发布步骤（AutoDL 无卡模式）

1. GitHub 网页新建仓库，先 Private、空仓库，不初始化 README / .gitignore / LICENSE。
2. 上传这个 ZIP 到 AutoDL 的 `/root/autodl-tmp/VAOD1/work` 并解压：
   `unzip -n VAOD_GitHub_Release_Kit_20261108.zip`
3. 在工作目录：
   `PY=/root/autodl-tmp/VAOD1/envs/vaod311/bin/python`
4. 只读盘点：
   `$PY VAOD_GitHub_Release_Kit_20261108/build_release.py --mode audit | tee /root/autodl-tmp/VAOD1/vaod_github_inventory.txt`
5. 确认当前是拥有最终完整源码的实例。如果盘点显示关键文件缺失，先不要发布；从另一实例只补齐经过核验的原始文件，不要用同名旧文件替代。
6. 创建独立发布目录（原始工作目录保持不动）：
   `$PY VAOD_GitHub_Release_Kit_20261108/build_release.py --mode stage`
7. 查看 `/root/autodl-tmp/VAOD1/VAOD-GitHub-release/docs/`，补齐候选三种子结果、Fig3/Fig4 源数据及脚本、论文消融，并核对第三方授权。
8. 发布目录里的 `README.md` 是初稿，部分执行命令以 TODO 标识；必须审阅并替换成经过确认的真实命令。
9. 确认 `.gitignore`、无密码、无 100MB 以上文件、没有误上传第三方源码及私有大文件。
10. 在发布目录执行 `git init -b main`, `git add .`, `git diff --cached --stat` 审阅后 `git commit -m 'Initial VAOD release'`。
11. 在 AutoDL 终端 `gh auth login`（如果已安装 GitHub CLI）完成网页登录授权；或使用 HTTPS + 细粒度 PAT，在 git 用户名/密码提示中输入用户名和 token，不要把 token 写入命令或聊天。
12. `git remote add origin https://github.com/你的用户名/VAOD-Viewpoint-Aware-Object-Discovery.git`，`git push -u origin main`。
13. 网页逐一检查 README、源码、结果、复现信息。确认权利与安全后再更改为 Public，然后把实际仓库 URL 写入 LaTeX 作者栏。

注意：`build_release.py` 不跑任何 GPU 实验，不访问 GitHub，也不会修改原工作目录。它只复制候选代码和少量指定结果；不能证明复制完就已经是可复现的最终发布包。
